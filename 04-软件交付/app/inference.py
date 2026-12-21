from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageGrab, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DISEASE_SCORE = 0.50
HEALTH_SCORE = 0.65
DISEASE_MARGIN = 0.10
PEST_SCORE = 0.45


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float


@dataclass(frozen=True)
class DiseaseResult:
    crop: Prediction
    health: Prediction
    candidates: tuple[Prediction, ...]
    status: str


@dataclass(frozen=True)
class Detection:
    prediction: Prediction
    box: tuple[float, float, float, float]


SUPPORTED_FORMATS = ("JPEG", "PNG", "BMP", "WEBP")


def read_image(path: Path) -> Image.Image:
    try:
        with Image.open(path, formats=SUPPORTED_FORMATS) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except FileNotFoundError as exc:
        raise ValueError("找不到该文件。请重新选择照片。") from exc
    except PermissionError as exc:
        raise ValueError("没有权限读取该文件。请复制到可访问的文件夹后重试。") from exc
    except UnidentifiedImageError as exc:
        raise ValueError("图片格式不受支持或文件已损坏。请选择 JPG、PNG、BMP 或 WebP。") from exc
    except Image.DecompressionBombError as exc:
        raise ValueError("照片尺寸过大。请缩小图片后重新导入。") from exc
    except OSError as exc:
        raise ValueError("无法读取完整图片。请重新保存图片后重试。") from exc


def read_clipboard_image() -> Image.Image:
    try:
        item = ImageGrab.grabclipboard()
        if isinstance(item, Image.Image):
            return ImageOps.exif_transpose(item).convert("RGB")
    except (OSError, RuntimeError, Image.DecompressionBombError) as exc:
        raise ValueError("读取系统剪贴板失败。请重新复制图片后重试。") from exc
    if isinstance(item, list) and item:
        raise ValueError("剪贴板内是文件路径。请选择「导入文件」，或在图片应用中复制图像内容。")
    raise ValueError("剪贴板内没有图像。请先复制照片或截图，再选择「粘贴图片」。")


def session(path: Path) -> ort.InferenceSession:
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型文件 {path.name}，请检查 models 文件夹。")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(path.read_bytes(), sess_options=options, providers=["CPUExecutionProvider"])


def top_predictions(logits, labels, count) -> tuple[Prediction, ...]:
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    return tuple(Prediction(labels[index], float(probabilities[index]))
                 for index in np.argsort(-probabilities)[:count])


class DiseaseModel:
    def __init__(self):
        self.network = session(MODELS / "disease.onnx")
        self.labels = json.loads((MODELS / "disease_labels.json").read_text(encoding="utf-8"))

    def predict(self, image: Image.Image) -> DiseaseResult:
        resized = image.resize((224, 224), Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32) / 255
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = ((pixels - mean) / std).transpose(2, 0, 1)[None]
        crop_logits, health_logits, full_logits = self.network.run(
            ["crop", "health", "full"], {"image": tensor},
        )
        crop, = top_predictions(crop_logits[0], self.labels["crop_classes"], 1)
        health, = top_predictions(health_logits[0], self.labels["health_classes"], 1)
        candidates = top_predictions(full_logits[0], self.labels["full_classes"], 3)
        first, second, _ = candidates
        healthy = first.label.endswith(" healthy")
        label_crop = next(name for name in self.labels["crop_classes"] if first.label.startswith(name + " "))
        status = "uncertain"
        if health.score >= HEALTH_SCORE and (health.label == "healthy") == healthy:
            if healthy and crop.label == label_crop:
                status = "healthy"
            elif not healthy:
                status = "diseased"
                if (first.score >= DISEASE_SCORE and first.score - second.score >= DISEASE_MARGIN
                        and crop.label == label_crop):
                    status = "specific"
        return DiseaseResult(crop, health, candidates, status)


class PestModel:
    def __init__(self):
        self.network = session(MODELS / "pests.onnx")
        self.labels = json.loads((MODELS / "pest_labels.json").read_text(encoding="utf-8"))
        self.input = self.network.get_inputs()[0]
        self.size = int(self.input.shape[2])

    def predict(self, image: Image.Image) -> tuple[Detection, ...]:
        width, height = image.size
        scale = min(self.size / width, self.size / height)
        target = (round(width * scale) or 1, round(height * scale) or 1)
        padding = ((self.size - target[0]) // 2, (self.size - target[1]) // 2)
        canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        canvas.paste(image.resize(target, Image.Resampling.BILINEAR), padding)
        tensor = (np.asarray(canvas, dtype=np.float32) / 255).transpose(2, 0, 1)[None]
        raw, = self.network.run(None, {self.input.name: tensor})
        rows = raw[0].T
        if rows.shape[1] != 4 + len(self.labels):
            raise ValueError("害虫权重的输出形状与标签表不匹配。")
        class_scores = rows[:, 4:]
        class_ids = class_scores.argmax(axis=1)
        scores = class_scores[np.arange(len(rows)), class_ids]
        keep = scores >= PEST_SCORE
        centers, extents = rows[keep, :2], rows[keep, 2:4] / 2
        boxes = np.concatenate((centers - extents, centers + extents), axis=1)
        boxes[:, 0::2] = ((boxes[:, 0::2] - padding[0]) * width / target[0]).clip(0, width)
        boxes[:, 1::2] = ((boxes[:, 1::2] - padding[1]) * height / target[1]).clip(0, height)
        scores, class_ids = scores[keep], class_ids[keep]
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, class_ids = boxes[valid], scores[valid], class_ids[valid]
        return tuple(
            Detection(Prediction(self.labels[class_ids[i]], float(scores[i])),
                      tuple(float(value) for value in boxes[i]))
            for i in suppress_overlapping(boxes, scores)
        )


def suppress_overlapping(boxes: np.ndarray, scores: np.ndarray) -> list[int]:
    order = np.argsort(-scores)[:300]
    selected = []
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    while len(order) and len(selected) < 20:
        best = order[0]
        selected.append(int(best))
        rest = order[1:]
        top_left = np.maximum(boxes[best, :2], boxes[rest, :2])
        bottom_right = np.minimum(boxes[best, 2:], boxes[rest, 2:])
        overlap = np.prod(np.maximum(bottom_right - top_left, 0), axis=1)
        union = areas[best] + areas[rest] - overlap
        order = rest[overlap / union < 0.45]
    return selected
