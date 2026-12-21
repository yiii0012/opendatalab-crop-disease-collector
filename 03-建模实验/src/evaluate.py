# -*- coding: utf-8 -*-
r"""在 test 集上评估最佳模型。

用法：
    .\.venv\Scripts\python.exe src\evaluate.py

输出（outputs/）：
    test_metrics.txt            三任务 accuracy / macro-F1 / 每类报告
    confusion_crop.png         作物种类混淆矩阵
    confusion_health.png       健康状态混淆矩阵
    confusion_full.png         25 类细粒度混淆矩阵
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score)
from torch.utils.data import DataLoader

import config as C
from dataset import CropDiseaseDataset, build_transforms
from model import MultiTaskCropModel


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    store = {t: {"y": [], "p": [], "prob": []} for t in ("crop", "health", "full")}
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        for task in store:
            logits = outputs[task].cpu()
            prob = torch.softmax(logits, dim=1)
            store[task]["y"].extend(labels[task].numpy().tolist())
            store[task]["p"].extend(prob.argmax(1).numpy().tolist())
            store[task]["prob"].append(prob.numpy())
    for task in store:
        store[task]["y"] = np.array(store[task]["y"])
        store[task]["p"] = np.array(store[task]["p"])
        store[task]["prob"] = np.concatenate(store[task]["prob"], axis=0)
    return store


def plot_confusion(y_true, y_pred, class_names, title, save_path, figsize=None):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    figsize = figsize or (max(6, 0.55 * len(class_names) + 2),
                          max(5, 0.5 * len(class_names) + 2))
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=class_names, yticklabels=class_names,
           title=title, ylabel="True label", xlabel="Predicted label")
    plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=7)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    if not C.BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到模型 {C.BEST_MODEL_PATH}，请先运行 train.py。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(C.BEST_MODEL_PATH, map_location=device, weights_only=False)
    label_maps = ckpt["label_maps"]

    test_ds = CropDiseaseDataset("test", label_maps, build_transforms(False))
    test_loader = DataLoader(test_ds, batch_size=C.DEFAULT_BATCH_SIZE,
                             shuffle=False, num_workers=0)

    model = MultiTaskCropModel(
        n_crops=len(label_maps["crop_classes"]),
        n_health=len(label_maps["health_classes"]),
        n_full=len(label_maps["full_classes"]),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[加载] {C.BEST_MODEL_PATH}（epoch={ckpt.get('epoch')}）")
    print(f"[数据] test={len(test_ds)}")

    preds = collect_predictions(model, test_loader, device)

    lines = []
    def out(text=""):
        print(text)
        lines.append(text)

    out("=" * 70)
    out("农作物种类 / 健康状态 / 具体病害 多任务模型 —— 测试集评估")
    out("=" * 70)
    out(f"样本数: {len(test_ds)}    模型 epoch: {ckpt.get('epoch')}")

    task_names = {
        "crop": ("作物种类", label_maps["crop_classes"]),
        "health": ("健康状态", label_maps["health_classes"]),
        "full": ("具体病害(25类)", label_maps["full_classes"]),
    }

    for task, (cn_name, classes) in task_names.items():
        y, p = preds[task]["y"], preds[task]["p"]
        acc = accuracy_score(y, p)
        macro_f1 = f1_score(y, p, average="macro", zero_division=0)
        weighted_f1 = f1_score(y, p, average="weighted", zero_division=0)
        out("\n" + "-" * 70)
        out(f"【{cn_name}】 accuracy={acc:.4f}  macro-F1={macro_f1:.4f}  "
            f"weighted-F1={weighted_f1:.4f}")
        out("-" * 70)
        report = classification_report(
            y, p, labels=list(range(len(classes))), target_names=classes,
            digits=4, zero_division=0)
        out(report)

        fig_path = C.OUTPUT_DIR / f"confusion_{task}.png"
        plot_confusion(y, p, classes, f"Confusion matrix - {task}", fig_path)
        out(f"混淆矩阵已保存: {fig_path}")

    # 一致性：具体病害头中的 healthy 类 与 健康头是否一致
    full_classes = label_maps["full_classes"]
    healthy_full_ids = [i for i, name in enumerate(full_classes) if name.endswith("healthy")]
    full_health_pred = np.array([
        1 if p in healthy_full_ids else 0 for p in preds["full"]["p"]
    ])
    agree = (full_health_pred == preds["health"]["p"]).mean()
    out("\n" + "-" * 70)
    out(f"【两头一致性】健康头与25类头的健康/病害结论一致率: {agree:.4f}")
    out("-" * 70)

    # 逐图预测明细，便于回溯错误样本 / 写实验报告
    df_test = test_ds.df.reset_index(drop=True)
    detail = pd.DataFrame({
        "record_id": df_test["record_id"],
        "image_path": [str(p) for p in test_ds._resolved],
        "true_crop": [label_maps["crop_classes"][i] for i in preds["crop"]["y"]],
        "pred_crop": [label_maps["crop_classes"][i] for i in preds["crop"]["p"]],
        "crop_conf": preds["crop"]["prob"].max(axis=1).round(4),
        "true_health": [label_maps["health_classes"][i] for i in preds["health"]["y"]],
        "pred_health": [label_maps["health_classes"][i] for i in preds["health"]["p"]],
        "health_conf": preds["health"]["prob"].max(axis=1).round(4),
        "true_full": [label_maps["full_classes"][i] for i in preds["full"]["y"]],
        "pred_full": [label_maps["full_classes"][i] for i in preds["full"]["p"]],
        "full_conf": preds["full"]["prob"].max(axis=1).round(4),
    })
    pred_csv = C.OUTPUT_DIR / "test_predictions.csv"
    detail.to_csv(pred_csv, index=False, encoding="utf-8-sig")
    out(f"\n逐图预测明细已保存: {pred_csv}")

    C.METRICS_TXT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[保存] 评估报告: {C.METRICS_TXT_PATH}")


if __name__ == "__main__":
    main()
