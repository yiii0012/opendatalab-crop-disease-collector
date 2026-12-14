# -*- coding: utf-8 -*-
"""全局路径与训练超参数配置。

目录约定（脚本自动推导，也可用环境变量 CROP_DATA_ROOT 覆盖）：
    data/
      manifest.csv          # 数据清单（含 crop / disease / healthy / image_path）
      label_map.csv         # 25 个细分类别映射
      images/{train,val,test}/<label_slug>/*.jpg
      crop_disease/         # 本项目目录
        outputs/            # 模型、曲线、评估报告
        src/
"""
import os
from pathlib import Path

# crop_disease/src/config.py -> parents[0]=src, [1]=crop_disease, [2]=data
PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2]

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
