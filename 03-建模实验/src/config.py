# -*- coding: utf-8 -*-
"""数据目录与训练超参数。默认读取第二阶段最终集，也可设置 CROP_DATA_ROOT。"""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_DIR.parent / "02-数据集构建" / "data" / "final"

DATA_ROOT = Path(os.environ.get("CROP_DATA_ROOT", str(DEFAULT_DATA_ROOT)))
MANIFEST_PATH = DATA_ROOT / "manifest.csv"
LABEL_MAP_PATH = DATA_ROOT / "label_map.csv"
IMAGES_DIR = DATA_ROOT / "images"

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = OUTPUT_DIR / "best_model.pth"
HISTORY_CSV_PATH = OUTPUT_DIR / "history.csv"
HISTORY_FIG_PATH = OUTPUT_DIR / "training_curves.png"
METRICS_TXT_PATH = OUTPUT_DIR / "test_metrics.txt"

# ImageNet 归一化（迁移学习预训练权重要求）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 默认训练参数（CPU 也能跑；有 GPU 会自动使用 cuda）
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 15          # 前 FREEZE_EPOCHS 轮冻结 backbone 训头部，之后整体微调
DEFAULT_FREEZE_EPOCHS = 2
DEFAULT_HEAD_LR = 1e-3
DEFAULT_FINETUNE_LR = 1e-4
DEFAULT_WEIGHT_DECAY = 1e-4
RANDOM_SEED = 42

# 三个任务的损失权重：25 类细粒度为主任务，作物/健康为辅助任务
LOSS_W_FULL = 1.0
LOSS_W_CROP = 0.5
LOSS_W_HEALTH = 0.5
