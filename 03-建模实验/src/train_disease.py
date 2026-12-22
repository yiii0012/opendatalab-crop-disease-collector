"""Fit and evaluate a leaf classifier using the existing PlantDoc split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parent
TASKS = ("crop", "health", "full")
RESNET_SHA256 = "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8"


def load_models(baseline: Path, resnet_weights: Path):
    sys.path.insert(0, str(baseline.resolve().parents[1] / "src"))
    from model import MultiTaskCropModel

    checkpoint = torch.load(baseline, map_location="cpu", weights_only=True)
    maps = checkpoint["label_maps"]
    labels = [maps[key] for key in ("crop_classes", "health_classes", "full_classes")]
    mobile = MultiTaskCropModel(*map(len, labels), pretrained=False)
    mobile.load_state_dict(checkpoint["model_state"])
    if hashlib.sha256(resnet_weights.read_bytes()).hexdigest() != RESNET_SHA256:
        raise ValueError("Expected the pinned torchvision ResNet18 ImageNet checkpoint.")
    residual = resnet18(weights=None)
    # This pinned torchvision release uses the legacy serialization format.
    residual.load_state_dict(torch.load(resnet_weights, map_location="cpu", weights_only=False))
    return mobile.eval(), residual.eval(), labels


def get_records(data_root: Path):
    with (data_root / "manifest.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    records = {split: [r for r in rows if r["split"] == split] for split in ("train", "val", "test")}
    ids = [{r["group_id"] for r in part} for part in records.values()]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i)):
        raise ValueError("The manifest contains groups shared across splits.")
    if any(not split for split in records.values()):
        raise ValueError("Expected nonempty train, val, and test splits.")
    return records


def image_tensor(image: Image.Image):
    pixels = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    pixels = (pixels - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32)
    return torch.from_numpy(pixels.transpose(2, 0, 1))


class Features(nn.Module):
    def __init__(self, mobile, residual):
        super().__init__()
        self.mobile = mobile
        self.residual = residual

    def forward(self, image):
        batch = image.shape[0]
        views = torch.cat((image, torch.flip(image, dims=(-1,))), dim=0)
        mobile = self.mobile.backbone(views)
        network = self.residual
        value = network.layer1(network.maxpool(network.relu(network.bn1(network.conv1(views)))))
        stage2 = network.layer2(value)
        stage3 = network.layer3(stage2)
        stage4 = network.layer4(stage3)
        embeddings = [mobile]
        embeddings.extend(stage.mean(dim=(2, 3)) for stage in (stage2, stage3, stage4))
        features = tuple(F.normalize(part[:batch] + part[batch:], dim=1) for part in embeddings)
        logits = tuple(head(mobile) for head in (self.mobile.crop_head, self.mobile.health_head, self.mobile.full_head))
        before = tuple(part[:batch] for part in logits)
        flipped = tuple((part[:batch] + part[batch:]) / 2 for part in logits)
        return features, before, flipped


@torch.inference_mode()
def extract(features, records, root, labels, batch_size):
    outputs = []
    truth = []
    for offset in range(0, len(records), batch_size):
        images = []
        for row in records[offset:offset + batch_size]:
            relative = Path(row["image_path"])
            if "images" not in relative.parts:
                raise ValueError(f"Missing images folder in {relative}")
            address = root.joinpath(*relative.parts[relative.parts.index("images"):])
            with Image.open(address) as image:
                images.append(image_tensor(image.convert("RGB")))
            health = "healthy" if row["healthy"].lower() == "true" else "diseased"
            truth.append([classes.index(label) for classes, label in zip(
                labels, (row["crop"], health, row["label"]), strict=True)])
        outputs.append(features(torch.stack(images)))
    groups = tuple(tuple(torch.cat(parts).numpy() for parts in zip(*(batch[index] for batch in outputs)))
                   for index in range(3))
    return (*groups, np.array(truth).T)


def select_features(parts, kind):
    if kind == "mobile":
        return parts[0]
    if kind == "resnet":
        return concatenate(parts[-2:])
    if kind == "all":
        return concatenate(parts)
    return concatenate((parts[0], parts[-1]))


def concatenate(parts):
    # Each normalized layer contributes equally to the combined similarity.
    if isinstance(parts[0], torch.Tensor):
        return torch.cat(parts, dim=1) / len(parts) ** 0.5
    return np.concatenate(parts, axis=1) / len(parts) ** 0.5


def scores(logits, truth, num_classes):
    prediction = logits.argmax(axis=1)
    pairs = np.bincount(truth * num_classes + prediction, minlength=num_classes ** 2)
    confusion = pairs.reshape(num_classes, num_classes)
    counts = confusion.sum(axis=0) + confusion.sum(axis=1)
    macro = (2 * confusion.diagonal() / counts.clip(1)).mean()
    return {"accuracy": float((prediction == truth).mean()), "macro_f1": float(macro)}


def nll(logits, truth):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return (np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(truth)), truth]).mean()


def kernel_similarity(cosine, gamma):
    return cosine if gamma == 0 else np.exp((cosine - 1) * gamma)


def choose_heads(train, val, labels):
    train_features, _, _, train_labels = train
    val_features, old, flipped, val_labels = val
    configs = []
    best_ranks = []
    for index, classes in enumerate(labels):
        baseline = scores(old[index], val_labels[index], len(classes))
        candidates = [
            (baseline, {"kind": "baseline"}, old[index]),
            (scores(flipped[index], val_labels[index], len(classes)), {"kind": "flip"}, flipped[index]),
        ]
        configs.append(candidates[0][1])
        best_ranks.append(candidates)

    targets = np.concatenate([np.eye(len(classes), dtype=np.float32)[target]
                              for classes, target in zip(labels, train_labels, strict=True)], axis=1)
    split_at = np.cumsum([len(group) for group in labels[:-1]])
    for kind in ("mobile", "resnet", "mobile+resnet", "all"):
        basis = select_features(train_features, kind)
        validation = select_features(val_features, kind)
        training_cosine = basis @ basis.T
        validation_cosine = validation @ basis.T
        for gamma in (0, 1, 3):
            training_kernel = kernel_similarity(training_cosine, gamma)
            validation_kernel = kernel_similarity(validation_cosine, gamma)
            diagonal = np.diag_indices_from(training_kernel)
            for regularization in (0.05, 0.25, 1.0):
                kernel = training_kernel.copy()
                kernel[diagonal] += regularization
                coefficients = np.linalg.solve(kernel, targets)
                validation_scores = np.split(validation_kernel @ coefficients, split_at, axis=1)
                for i, predicted in enumerate(validation_scores):
                    # Fit only a single score scale to the validation outputs.
                    scale = min((2, 4, 6, 8, 12, 16), key=lambda n: nll(predicted * n, val_labels[i]))
                    for mix in (0, 0.25, 0.5):
                        combined = (1 - mix) * predicted * scale + mix * flipped[i]
                        entry = {"kind": kind, "gamma": gamma, "regularization": regularization,
                                 "scale": scale, "mix": mix}
                        best_ranks[i].append((scores(combined, val_labels[i], len(labels[i])), entry, combined))

    selection = []
    for i, candidates in enumerate(best_ranks):
        metric, setting, logits = max(candidates, key=lambda row: (
            row[0]["accuracy"], row[0]["macro_f1"], -nll(row[2], val_labels[i]),
        ))
        if setting["kind"] not in {"baseline", "flip"}:
            basis = select_features(train_features, setting["kind"])
            matrix = kernel_similarity(basis @ basis.T, setting["gamma"])
            matrix[np.diag_indices_from(matrix)] += setting["regularization"]
            target = np.eye(len(labels[i]), dtype=np.float32)[train_labels[i]]
            configs[i] = {**setting, "basis": basis, "coefficients": np.linalg.solve(matrix, target)}
        else:
            configs[i] = setting
        selection.append({"validation": metric, "configuration": setting,
                          "baseline_validation": scores(old[i], val_labels[i], len(labels[i]))})
        print(TASKS[i], selection[-1], flush=True)
    return configs, selection


class FittedHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.kind = config["kind"]
        if self.kind not in {"baseline", "flip"}:
            self.gamma = config["gamma"]
            self.scale = config["scale"]
            self.mix = config["mix"]
            self.register_buffer("basis", torch.from_numpy(config["basis"]))
            self.register_buffer("coefficients", torch.from_numpy(config["coefficients"]))

    def forward(self, parts, baseline, flipped):
        if self.kind == "baseline":
            return baseline
        if self.kind == "flip":
            return flipped
        cosine = select_features(parts, self.kind) @ self.basis.T
        kernel = cosine if self.gamma == 0 else torch.exp((cosine - 1) * self.gamma)
        return (1 - self.mix) * self.scale * (kernel @ self.coefficients) + self.mix * flipped


class ImprovedModel(nn.Module):
    def __init__(self, features, heads):
        super().__init__()
        self.features = features
        self.heads = nn.ModuleList(heads)

    def forward(self, image):
        parts, old, flipped = self.features(image)
        return tuple(head(parts, old[i], flipped[i]) for i, head in enumerate(self.heads))


def evaluate(model, test, labels):
    test_features, baseline_logits, flipped_logits, test_targets = test
    tensors = tuple(torch.from_numpy(part) for part in test_features)
    with torch.inference_mode():
        prediction = tuple(
            head(tensors, torch.from_numpy(baseline), torch.from_numpy(flipped)).numpy()
            for head, baseline, flipped in zip(model.heads, baseline_logits, flipped_logits, strict=True)
        )
    results = {
        task: {"baseline_test": scores(old, target, len(classes)),
               "candidate_test": scores(new, target, len(classes))}
        for task, old, new, target, classes in zip(TASKS, baseline_logits, prediction, test_targets, labels, strict=True)
    }
    for task, summary in results.items():
        print(task, summary, flush=True)
    return results


def export(model, output):
    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(model, dummy, str(output), opset_version=17, dynamo=False,
                      input_names=["image"], output_names=list(TASKS))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    network = ort.InferenceSession(output.read_bytes(), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = dummy.numpy()
    with torch.inference_mode():
        expected = model(dummy)
    for torch_value, onnx_value in zip(expected, network.run(None, {"image": inputs}), strict=True):
        np.testing.assert_allclose(torch_value.numpy(), onnx_value, atol=0.0004, rtol=0.002)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--resnet", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    mobile, residual, labels = load_models(args.baseline, args.resnet)
    features = Features(mobile, residual).eval()
    records = get_records(args.data)
    parts = {}
    for split in ("train", "val"):
        print(f"Extracting {split} features from {len(records[split])} photographs", flush=True)
        parts[split] = extract(features, records[split], args.data, labels, 16)
    configs, selection = choose_heads(parts["train"], parts["val"], labels)
    model = ImprovedModel(features, [FittedHead(config) for config in configs]).eval()
    print(f"Evaluating selected heads on {len(records['test'])} test photographs", flush=True)
    test = extract(features, records["test"], args.data, labels, 16)
    evaluation = evaluate(model, test, labels)
    export(model, args.output)
    metrics = {task: {**summary, **evaluation[task]} for task, summary in zip(TASKS, selection, strict=True)}
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
