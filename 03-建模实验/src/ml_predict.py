# -*- coding: utf-8 -*-
r"""传统机器学习入选模型推理（指南三第 9 步保存的模型）。

加载 outputs/ml/final_ml_model.joblib（深度特征 + StandardScaler + SVM），
对单张图片或整个文件夹预测 25 类“作物-病害”标签。

用法（在 crop_disease 目录下）：
    .\.venv\Scripts\python.exe src\ml_predict.py 图片.jpg
    .\.venv\Scripts\python.exe src\ml_predict.py 图片文件夹
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

import config as C
from predict import collect_images, translate_full

MODEL_PATH = C.OUTPUT_DIR / "ml" / "final_ml_model.joblib"


def build_extractor():
    net = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    net.classifier = torch.nn.Identity()
    net.eval()
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD),
    ])
    return net, tfm


@torch.no_grad()
def embed(net, tfm, paths):
    feats = []
    for p in paths:
        with Image.open(p) as im:
            x = tfm(im.convert("RGB")).unsqueeze(0)
        feats.append(net(x).numpy()[0])
    return np.stack(feats)


def main():
    if len(sys.argv) < 2:
        print("用法: python src/ml_predict.py <图片或文件夹> [...]")
        sys.exit(1)
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到模型 {MODEL_PATH}，请先运行 ml_experiments.py。")

    bundle = joblib.load(MODEL_PATH)
    model, scaler = bundle["model"], bundle["scaler"]
    classes = bundle["classes"]["full"]
    print(f"[加载] 方案: {bundle['scheme']}；SVM 参数: {bundle.get('best_svm_params')}")

    paths = collect_images(sys.argv[1:])
    if not paths:
        print("未找到图片（支持 jpg/png/bmp/webp）。")
        return

    net, tfm = build_extractor()
    X = scaler.transform(embed(net, tfm, paths))
    preds = model.predict(X)

    for p, idx in zip(paths, preds):
        label = classes[int(idx)]
        print(f"{p}\n  -> {translate_full(label)}（{label}）")


if __name__ == "__main__":
    main()
