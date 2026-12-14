# -*- coding: utf-8 -*-
r"""单图 / 批量推理脚本。

用法（在 crop_disease 目录下）：
    .\.venv\Scripts\python.exe src\predict.py 图片路径.jpg
    .\.venv\Scripts\python.exe src\predict.py 某个图片文件夹
    .\.venv\Scripts\python.exe src\predict.py a.jpg b.jpg --topk 3

输出三个头的结论：作物种类、健康/病害、具体病害类别及置信度。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

import config as C
from dataset import build_transforms
from model import MultiTaskCropModel

# 英文标签 -> 中文（仅用于展示，不影响模型）
CROP_ZH = {
    "Apple": "苹果", "Bell pepper": "甜椒", "Blueberry": "蓝莓", "Corn": "玉米",
    "Grape": "葡萄", "Peach": "桃", "Potato": "马铃薯", "Raspberry": "树莓",
    "Soybean": "大豆", "Squash": "南瓜", "Strawberry": "草莓", "Tomato": "番茄",
}
DISEASE_ZH = {
    "healthy": "健康", "rust": "锈病", "scab": "黑星病",
    "bacterial spot": "细菌性斑点病", "gray leaf spot": "灰斑病",
    "leaf blight": "叶枯病", "black rot": "黑腐病",
    "early blight": "早疫病", "late blight": "晚疫病",
    "powdery mildew": "白粉病", "Septoria leaf spot": "斑枯病",
    "mold": "叶霉病", "yellow leaf curl virus": "黄化曲叶病毒病",
}
IMAGE_SUFFIX = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def translate_full(label: str) -> str:
    """'Tomato late blight' -> '番茄 晚疫病'；兼容 'Bell pepper healthy' 这类多词作物名。"""
    for crop_en in sorted(CROP_ZH, key=len, reverse=True):
        if label == crop_en:
            return CROP_ZH[crop_en]
        prefix = crop_en + " "
        if label.startswith(prefix):
            disease_en = label[len(prefix):]
            disease_zh = DISEASE_ZH.get(disease_en, disease_en)
            return f"{CROP_ZH[crop_en]} {disease_zh}"
    return label


def translate_crop(name: str) -> str:
    return CROP_ZH.get(name, name)


def translate_health(name: str) -> str:
    return {"healthy": "健康", "diseased": "病害"}.get(name, name)


def collect_images(paths: list[str]) -> list[Path]:
    images = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            images.extend(q for q in sorted(p.rglob("*")) if q.suffix.lower() in IMAGE_SUFFIX)
        elif p.exists():
            images.append(p)
        else:
            print(f"[跳过] 路径不存在: {raw}")
    return images


@torch.no_grad()
def predict_one(model, transform, image_path: Path, label_maps, device, topk: int = 3):
    with Image.open(image_path) as im:
        x = transform(im.convert("RGB")).unsqueeze(0).to(device)

    outputs = model(x)
    result = {"image": str(image_path)}

    for task, key in [("crop", "crop_classes"), ("health", "health_classes"),
                      ("full", "full_classes")]:
        prob = F.softmax(outputs[task], dim=1)[0]
        k = min(topk, prob.numel())
        top_prob, top_idx = torch.topk(prob, k)
        classes = label_maps[key]
        result[task] = {
            "label": classes[top_idx[0].item()],
            "confidence": round(top_prob[0].item(), 4),
            "topk": [{"label": classes[i.item()], "confidence": round(v.item(), 4)}
                     for v, i in zip(top_prob, top_idx)],
        }

    # 最终诊断以 25 类头为准，并结合健康头
    full_label = result["full"]["label"]
    is_healthy_by_full = full_label.endswith("healthy")
    result["diagnosis"] = {
        "crop_zh": translate_crop(result["crop"]["label"]),
        "health_zh": translate_health(result["health"]["label"]),
        "disease_zh": translate_full(full_label),
        "is_healthy": is_healthy_by_full,
        "note": ("模型判定为健康叶片" if is_healthy_by_full
                 else f"疑似 {translate_full(full_label)}"),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="农作物病害模型推理")
    parser.add_argument("images", nargs="+", help="图片文件或包含图片的文件夹")
    parser.add_argument("--model", type=str, default=str(C.BEST_MODEL_PATH))
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型 {model_path}，请先运行 train.py 完成训练。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    label_maps = ckpt["label_maps"]

    model = MultiTaskCropModel(
        n_crops=len(label_maps["crop_classes"]),
        n_health=len(label_maps["health_classes"]),
        n_full=len(label_maps["full_classes"]),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    transform = build_transforms(False)

    images = collect_images(args.images)
    if not images:
        print("没有找到可推理的图片（支持 jpg/png/bmp/webp）。")
        return

    results = []
    for p in images:
        r = predict_one(model, transform, p, label_maps, device, args.topk)
        results.append(r)
        if not args.json:
            d = r["diagnosis"]
            print("=" * 70)
            print(f"图片: {r['image']}")
            print(f"  作物种类 : {d['crop_zh']}（{r['crop']['label']}，"
                  f"置信度 {r['crop']['confidence']:.2%}）")
            print(f"  健康状态 : {d['health_zh']}（{r['health']['label']}，"
                  f"置信度 {r['health']['confidence']:.2%}）")
            print(f"  具体类别 : {d['disease_zh']}（{r['full']['label']}，"
                  f"置信度 {r['full']['confidence']:.2%}）")
            if args.topk > 1:
                topk_str = "；".join(
                    f"{translate_full(t['label'])} {t['confidence']:.2%}"
                    for t in r["full"]["topk"][1:])
                if topk_str:
                    print(f"  其他候选 : {topk_str}")

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    elif len(results) > 1:
        print("=" * 70)
        print(f"共推理 {len(results)} 张图片。")


if __name__ == "__main__":
    main()
