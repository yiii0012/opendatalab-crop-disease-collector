# -*- coding: utf-8 -*-
"""为传统机器学习实验提取并缓存特征。

两类特征：
1. deep：ImageNet 预训练 MobileNetV3-Small 的 576 维池化特征（冻结、不微调），
   属于通用迁移学习特征，不接触本数据集标签，避免特征提取阶段的信息泄露。
2. hsv：HSV 三通道颜色直方图（每通道 32 bin，共 96 维），作为手工特征对照。

输出 outputs/ml/features.npz，包含 train/val/test 的特征、三类标签、record_id、路径。
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import models, transforms

import config as C
from dataset import CropDiseaseDataset, build_label_maps, build_transforms, load_manifest

OUT_DIR = C.OUTPUT_DIR / "ml"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_PATH = OUT_DIR / "features.npz"


def hsv_histogram(path, bins: int = 32) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((64, 64))
        hsv = np.asarray(im.convert("HSV"), dtype=np.uint8)
    feats = []
    for ch in range(3):
        hist, _ = np.histogram(hsv[:, :, ch], bins=bins, range=(0, 256))
        hist = hist.astype(np.float32)
        s = hist.sum()
        if s > 0:
            hist /= s
        feats.append(hist)
    return np.concatenate(feats)


@torch.no_grad()
def extract_deep(model, loader, device):
    model.eval()
    feats = []
    for images, _ in loader:
        images = images.to(device)
        f = model(images)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_manifest()
    label_maps = build_label_maps(df)

    try:
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    except Exception as e:
        print(f"[警告] 预训练权重加载失败({e})，使用随机权重（仅用于流程验证）。")
        net = models.mobilenet_v3_small(weights=None)
    net.classifier = torch.nn.Identity()
    net.to(device)

    blob = {}
    for split in ("train", "val", "test"):
        ds = CropDiseaseDataset(split, label_maps, build_transforms(False))
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        print(f"[{split}] {len(ds)} 张，提取深度特征 ...")
        deep = extract_deep(net, loader, device)
        hsv = np.stack([hsv_histogram(p) for p in ds._resolved])

        y_crop, y_health, y_full = [], [], []
        for i in range(len(ds)):
            _, lab = ds[i]
            y_crop.append(lab["crop"].item())
            y_health.append(lab["health"].item())
            y_full.append(lab["full"].item())

        blob[f"X_deep_{split}"] = deep.astype(np.float32)
        blob[f"X_hsv_{split}"] = hsv.astype(np.float32)
        blob[f"y_crop_{split}"] = np.array(y_crop, dtype=np.int64)
        blob[f"y_health_{split}"] = np.array(y_health, dtype=np.int64)
        blob[f"y_full_{split}"] = np.array(y_full, dtype=np.int64)
        blob[f"rid_{split}"] = np.array(ds.df["record_id"].astype(str).tolist())
        blob[f"path_{split}"] = np.array([str(p) for p in ds._resolved])
        print(f"    deep={deep.shape}, hsv={hsv.shape}")

    blob["crop_classes"] = np.array(label_maps["crop_classes"])
    blob["health_classes"] = np.array(label_maps["health_classes"])
    blob["full_classes"] = np.array(label_maps["full_classes"])
    np.savez_compressed(FEATURE_PATH, **blob)
    print(f"[保存] {FEATURE_PATH}")


if __name__ == "__main__":
    main()
