"""Export the project checkpoint and the pinned IP102 checkpoint to ONNX."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "models"


class DiseaseExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        output = self.model(image)
        return output["crop"], output["health"], output["full"]


def write_labels(name, value):
    (OUTPUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export(model, size, file, names):
    input_image = torch.rand(1, 3, size, size)
    with torch.inference_mode():
        values = model(input_image)
    if isinstance(values, torch.Tensor):
        values = (values,)
    path = OUTPUT / file
    torch.onnx.export(model, input_image, str(path), opset_version=17, dynamo=False,
                      input_names=["image"], output_names=names)
    network = ort.InferenceSession(path.read_bytes(), providers=["CPUExecutionProvider"])
    predictions = network.run(names, {"image": input_image.numpy()})
    for expected, actual in zip(values, predictions, strict=True):
        np.testing.assert_allclose(actual, expected.numpy(), rtol=0.002, atol=0.0003)


def export_disease(checkpoint_path):
    sys.path.insert(0, str(checkpoint_path.resolve().parents[1] / "src"))
    from model import MultiTaskCropModel

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    labels = {key: checkpoint["label_maps"][key]
              for key in ("crop_classes", "health_classes", "full_classes")}
    model = MultiTaskCropModel(*(len(classes) for classes in labels.values()), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    export(DiseaseExport(model.eval()), 224, "disease.onnx", ["crop", "health", "full"])
    write_labels("disease_labels.json", labels)


def export_pests(checkpoint_path):
    from ultralytics.nn import tasks
    from ultralytics.nn.modules import block, conv, head
    from ultralytics.utils import IterableSimpleNamespace, loss, tal

    allowed = [
        set, tasks.DetectionModel, torch.nn.Sequential, torch.nn.Conv2d,
        torch.nn.BatchNorm2d, torch.nn.SiLU, torch.nn.ModuleList,
        torch.nn.MaxPool2d, torch.nn.Identity, torch.nn.Upsample, torch.nn.BCEWithLogitsLoss,
        conv.Conv, conv.Concat, conv.DWConv, block.C3k2, block.Bottleneck, block.C3k,
        block.SPPF, block.C2PSA, block.PSABlock, block.Attention, block.DFL,
        head.Detect, IterableSimpleNamespace, loss.v8DetectionLoss, tal.TaskAlignedAssigner,
        loss.BboxLoss, loss.DFLoss, np._core.multiarray.scalar, np.dtype,
        np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType, np.dtypes.Int32DType,
    ]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval()
    detect = model.model[-1]
    detect.export = True
    detect.format = "onnx"
    detect.dynamic = False
    labels = [model.names[i] for i in range(len(model.names))]
    if len(labels) != 102:
        raise ValueError("The IP102 checkpoint should contain 102 class labels.")
    export(model, 640, "pests.onnx", ["detections"])
    write_labels("pest_labels.json", labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disease", type=Path)
    parser.add_argument("--pests", type=Path)
    arguments = parser.parse_args()
    if not (arguments.disease or arguments.pests):
        parser.error("specify --disease and/or --pests")
    OUTPUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    if arguments.disease:
        export_disease(arguments.disease)
    if arguments.pests:
        export_pests(arguments.pests)
