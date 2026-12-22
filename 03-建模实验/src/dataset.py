# -*- coding: utf-8 -*-
"""数据集与标签编码。

读取 data/manifest.csv，输出：
    image: 3x224x224 张量
    labels: {"crop": 作物id, "health": 健康id(0=病害,1=健康), "full": 25类id}

注意：manifest 里的 image_path 前缀是数据卡片中的 ``data/final/images/``，
当前解压后的实际目录是 ``data/images/``，这里会自动做前缀重映射；
若仍找不到文件，再按 record_id 在 images/ 下全局索引兜底。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import config as C


def load_manifest() -> pd.DataFrame:
    if not C.MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"找不到 manifest.csv：{C.MANIFEST_PATH}\n"
            f"可设置环境变量 CROP_DATA_ROOT 指向数据集根目录（包含 manifest.csv 和 images/）。"
        )
    df = pd.read_csv(C.MANIFEST_PATH, encoding="utf-8-sig")
    required = {"record_id", "split", "label", "crop", "healthy", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"manifest.csv 缺少必要列：{sorted(missing)}")
    # healthy 可能被 pandas 解析成 bool，统一成字符串
    df["healthy"] = df["healthy"].astype(str).str.strip().str.lower()
    return df


def build_label_maps(df: pd.DataFrame):
    """返回三个任务的标签表。

    crop_classes:   按名称排序的作物列表（12）
    health_classes: 固定 ["diseased", "healthy"]，id 0/1
    full_classes:   按 label_id 排序的 25 个细分类别名
    """
    crop_classes = sorted(df["crop"].unique().tolist())

    # 25 类的 label_id 以 label_map.csv 为准（manifest 中可能没有该列）
    if C.LABEL_MAP_PATH.exists():
        label_df = pd.read_csv(C.LABEL_MAP_PATH, encoding="utf-8-sig")
        label_df = label_df.sort_values("label_id")
        full_classes = label_df["label"].tolist()
        full2id = {name: int(lid) for lid, name in zip(label_df["label_id"], label_df["label"])}
    else:
        full_classes = sorted(df["label"].unique().tolist())
        full2id = {name: i for i, name in enumerate(full_classes)}

    # 校验 manifest 中出现的标签都能映射
    unknown = set(df["label"].unique()) - set(full_classes)
    if unknown:
        raise ValueError(f"以下标签在 label_map.csv 中找不到：{sorted(unknown)}")

    health_classes = ["diseased", "healthy"]

    maps = {
        "crop2id": {c: i for i, c in enumerate(crop_classes)},
        "health2id": {h: i for i, h in enumerate(health_classes)},
        "full2id": full2id,
        "crop_classes": crop_classes,
        "health_classes": health_classes,
        "full_classes": full_classes,
    }
    return maps


def build_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD),
        ])
    # 图片在清洗阶段已统一为 224x224 letterbox，这里 Resize 仅作兜底
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD),
    ])


class CropDiseaseDataset(Dataset):
    def __init__(self, split: str, label_maps: dict, transform=None):
        assert split in {"train", "val", "test"}
        df = load_manifest()
        self.df = df[df["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"split={split} 没有样本，请检查 manifest.csv 的 split 列。")

        self.label_maps = label_maps
        self.transform = transform or build_transforms(train=(split == "train"))

        # record_id -> 实际路径 的兜底索引（只扫描一次）
        self._id_index = {}
        if C.IMAGES_DIR.exists():
            for p in C.IMAGES_DIR.rglob("*.jpg"):
                self._id_index.setdefault(p.stem, p)

        self._resolved = [self._resolve_path(row) for row in self.df.itertuples(index=False)]
        missing = [p for p in self._resolved if p is None or not Path(p).exists()]
        if missing:
            raise FileNotFoundError(
                f"{split} 集有 {len(missing)} 张图片找不到，例如：{missing[:3]}；"
                f"请确认 images/ 目录与 manifest.csv 同级。"
            )

    def _resolve_path(self, row) -> Path | None:
        rel = str(row.image_path).replace("\\", "/")
        marker = "data/final/images/"
        if marker in rel:
            rel = rel.split(marker, 1)[1]
        # 去掉可能的前导斜杠 / 盘符前缀
        rel = rel.lstrip("/")
        p = C.IMAGES_DIR / rel
        if p.exists():
            return p
        # 兜底：按文件名（record_id）全局查找
        return self._id_index.get(str(row.record_id))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self._resolved[idx]
        with Image.open(path) as im:
            image = im.convert("RGB")
        image = self.transform(image)

        health_name = "healthy" if row["healthy"] in {"true", "1", "yes"} else "diseased"
        labels = {
            "crop": torch.tensor(self.label_maps["crop2id"][row["crop"]], dtype=torch.long),
            "health": torch.tensor(self.label_maps["health2id"][health_name], dtype=torch.long),
            "full": torch.tensor(self.label_maps["full2id"][row["label"]], dtype=torch.long),
        }
        return image, labels


def compute_class_weights(df: pd.DataFrame, column: str, classes: list[str],
                          health: bool = False) -> torch.Tensor:
    """按有效样本数倒数计算类别权重，缓解作物样本不均衡。"""
    if health:
        values = df["healthy"].map(lambda x: "healthy" if str(x).lower() in {"true", "1", "yes"} else "diseased")
    else:
        values = df[column]
    counts = np.array([(values == c).sum() for c in classes], dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    weights = len(values) / (len(classes) * counts)
    return torch.tensor(weights, dtype=torch.float32)
