# -*- coding: utf-8 -*-
r"""训练入口：多任务农作物 / 健康状态 / 具体病害识别。

用法（在 crop_disease 目录下）：
    .\.venv\Scripts\python.exe src\train.py
    .\.venv\Scripts\python.exe src\train.py --epochs 20 --batch-size 16

输出：
    outputs/best_model.pth        验证集综合准确率最高的权重（含标签表）
    outputs/history.csv          每个 epoch 的损失与准确率
    outputs/training_curves.png  训练曲线
"""
from __future__ import annotations

import argparse
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as C
from dataset import (CropDiseaseDataset, build_label_maps, build_transforms,
                     compute_class_weights, load_manifest)
from model import MultiTaskCropModel


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == targets).float().mean().item()


def run_epoch(model, loader, criterion, device, optimizer=None, max_batches: int = 0):
    """optimizer 为 None 时执行验证/推理，否则训练一个 epoch。"""
    train = optimizer is not None
    model.train(train)

    total_loss = 0.0
    correct = {"crop": 0, "health": 0, "full": 0}
    n_samples = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch_idx, (images, labels) in enumerate(loader):
            if max_batches and batch_idx >= max_batches:
                break
            images = images.to(device)
            labels = {k: v.to(device) for k, v in labels.items()}

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = (
                C.LOSS_W_FULL * criterion["full"](outputs["full"], labels["full"])
                + C.LOSS_W_CROP * criterion["crop"](outputs["crop"], labels["crop"])
                + C.LOSS_W_HEALTH * criterion["health"](outputs["health"], labels["health"])
            )

            if train:
                loss.backward()
                optimizer.step()

            bs = images.size(0)
            total_loss += loss.item() * bs
            n_samples += bs
            for task in correct:
                correct[task] += (outputs[task].argmax(1) == labels[task]).sum().item()

    metrics = {"loss": total_loss / max(n_samples, 1)}
    for task in ("crop", "health", "full"):
        metrics[f"acc_{task}"] = correct[task] / max(n_samples, 1)
    return metrics


def plot_history(history: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(history["epoch"], history["train_loss"], "-o", label="train")
    axes[0].plot(history["epoch"], history["val_loss"], "-o", label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Total loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for task, title in [("full", "25-class disease"), ("crop", "Crop type"), ("health", "Healthy/Diseased")]:
        axes[1].plot(history["epoch"], history[f"val_acc_{task}"], "-o", label=title)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation accuracy")
    axes[1].set_title("Validation accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_ylim(0, 1.02)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="农作物种类 + 病害多任务识别训练")
    parser.add_argument("--epochs", type=int, default=C.DEFAULT_EPOCHS)
    parser.add_argument("--freeze-epochs", type=int, default=C.DEFAULT_FREEZE_EPOCHS,
                        help="前 N 个 epoch 冻结 backbone，只训练任务头")
    parser.add_argument("--batch-size", type=int, default=C.DEFAULT_BATCH_SIZE)
    parser.add_argument("--head-lr", type=float, default=C.DEFAULT_HEAD_LR)
    parser.add_argument("--finetune-lr", type=float, default=C.DEFAULT_FINETUNE_LR)
    parser.add_argument("--weight-decay", type=float, default=C.DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--max-batches", type=int, default=0,
                        help="每个 epoch 最多跑多少 batch（冒烟测试用，0 表示不限制）")
    parser.add_argument("--no-pretrained", action="store_true", help="不使用 ImageNet 预训练权重")
    args = parser.parse_args()

    set_seed(C.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[环境] device = {device}")
    if device.type == "cpu":
        print("[提示] 当前为 CPU 训练，750 张图 / 15 轮大约需要十几到几十分钟，请耐心等待。")

    # ---------- 数据 ----------
    df = load_manifest()
    label_maps = build_label_maps(df)
    print(f"[数据] 作物 {len(label_maps['crop_classes'])} 类，"
          f"健康状态 {len(label_maps['health_classes'])} 类，"
          f"细分类别 {len(label_maps['full_classes'])} 类")

    train_ds = CropDiseaseDataset("train", label_maps, build_transforms(True))
    val_ds = CropDiseaseDataset("val", label_maps, build_transforms(False))
    print(f"[数据] train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                             num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ---------- 模型 / 损失 ----------
    model = MultiTaskCropModel(
        n_crops=len(label_maps["crop_classes"]),
        n_health=len(label_maps["health_classes"]),
        n_full=len(label_maps["full_classes"]),
        pretrained=not args.no_pretrained,
    ).to(device)

    criterion = {
        "crop": nn.CrossEntropyLoss(
            weight=compute_class_weights(df, "crop", label_maps["crop_classes"]).to(device)),
        "health": nn.CrossEntropyLoss(
            weight=compute_class_weights(df, "", label_maps["health_classes"], health=True).to(device)),
        "full": nn.CrossEntropyLoss(
            weight=compute_class_weights(df, "label", label_maps["full_classes"]).to(device)),
    }

    # ---------- 两阶段优化 ----------
    model.freeze_backbone()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.head_lr, weight_decay=args.weight_decay)
    scheduler = None

    history = []
    best_score = -1.0
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        # 解冻 backbone，切换为更小学习率的整体微调
        if epoch == args.freeze_epochs + 1:
            model.unfreeze_backbone()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.finetune_lr, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(args.epochs - args.freeze_epochs, 1))
            print(f"[阶段] 第 {epoch} 轮起解冻 backbone，lr={args.finetune_lr}")

        t0 = time.time()
        train_metrics = run_epoch(model, train_loader, criterion, device,
                                 optimizer=optimizer, max_batches=args.max_batches)
        val_metrics = run_epoch(model, val_loader, criterion, device,
                                optimizer=None, max_batches=args.max_batches)
        if scheduler is not None:
            scheduler.step()

        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()},
               **{f"val_{k}": v for k, v in val_metrics.items()},
               "lr": optimizer.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)}
        history.append(row)

        score = (val_metrics["acc_full"] + val_metrics["acc_crop"] + val_metrics["acc_health"]) / 3
        print(f"Epoch {epoch:02d}/{args.epochs} ({row['sec']}s) "
              f"train_loss={train_metrics['loss']:.4f} | "
              f"val_loss={val_metrics['loss']:.4f} "
              f"crop={val_metrics['acc_crop']:.3f} "
              f"health={val_metrics['acc_health']:.3f} "
              f"full={val_metrics['acc_full']:.3f} "
              f"score={score:.3f}")

        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save({
                "model_state": model.state_dict(),
                "label_maps": label_maps,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "score": score,
            }, C.BEST_MODEL_PATH)

        pd.DataFrame(history).to_csv(C.HISTORY_CSV_PATH, index=False, encoding="utf-8-sig")
        plot_history(pd.DataFrame(history), C.HISTORY_FIG_PATH)

    print(f"\n[完成] 最佳 epoch={best_epoch}，综合 val score={best_score:.4f}")
    print(f"[保存] 模型：{C.BEST_MODEL_PATH}")
    print(f"[保存] 曲线：{C.HISTORY_FIG_PATH}")
    print("下一步：python src/evaluate.py  在测试集上评估；"
          "python src/predict.py <图片路径>  做单图推理。")


if __name__ == "__main__":
    main()
