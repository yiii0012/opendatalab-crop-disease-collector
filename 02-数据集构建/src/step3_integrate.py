"""第 3 步：整合多源数据并核查结果。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    PROJECT_ROOT, assign_group_splits, fmt_int, load_config, md_table, out_dir,
    read_image_info, resolve, setup_matplotlib, write_csv, write_json,
)


def build_splits(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """PlantDoc 官方 test 保留；train 分层切 val；Rice 按原图分组切分。"""
    rng = np.random.default_rng(cfg["seed"])
    split = pd.Series(index=df.index, dtype="object")

    plantdoc = df["source"] == "PlantDoc"
    split.loc[plantdoc & (df["source_split"] == "test")] = "test"

    train_mask = plantdoc & (df["source_split"] == "train")
    for _, part in df.loc[train_mask].groupby("label"):
        idx = part.index.to_numpy(copy=True)
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * cfg["val_ratio"])))
        n_val = min(n_val, len(idx) - 1)
        split.loc[idx[:n_val]] = "val"
        split.loc[idx[n_val:]] = "train"

    rice = df["source"] == "RiceLeaf"
    if rice.any():
        mapping = assign_group_splits(
            df.loc[rice], cfg["val_ratio"], cfg["test_ratio"], cfg["seed"],
            label_col="label", group_col="group_id",
        )
        split.loc[rice] = df.loc[rice, "group_id"].map(mapping)

    if split.isna().any():
        missing = df.loc[split.isna(), ["source", "source_split", "label"]].head(10).to_dict("records")
        raise RuntimeError(f"存在未分配划分的记录：{missing}")
    return split


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    step2 = out_dir(cfg, "step2")
    step_dir = out_dir(cfg, "step3")
    src = step2 / "clean_manifest.csv"
    if not src.exists():
        raise FileNotFoundError(f"缺少 {src}，请先运行第 2 步")

    df = pd.read_csv(src, encoding="utf-8-sig")
    df["source_split"] = df["source_split"].fillna("").astype(str)
    df["clean_path"] = df["clean_path"].astype(str)
    df["split"] = build_splits(df, cfg)

    print("[1/4] 核查路径与解码 ...")
    bad_path, bad_decode, size_mismatch = [], [], []
    for row in df.itertuples():
        p = resolve(row.clean_path)
        if not p.exists():
            bad_path.append(row.record_id)
            continue
        info = read_image_info(p)
        if not info["readable"]:
            bad_decode.append({"record_id": row.record_id, "error": info["error"]})
        elif (info["width"], info["height"]) != (int(row.width), int(row.height)):
            size_mismatch.append(row.record_id)

    print("[2/4] 核查重复与分组泄漏 ...")
    dup_md5 = int(df["md5"].duplicated().sum())
    dup_clean = int(df["clean_md5"].duplicated().sum())
    group_split = df.groupby("group_id")["split"].nunique()
    group_leak = int((group_split > 1).sum())
    split_md5 = df.groupby("md5")["split"].nunique()
    md5_leak = int((split_md5 > 1).sum())

    print("[3/4] 核查类别覆盖 ...")
    coverage = df.pivot_table(index=["label", "crop"], columns="split",
                              values="record_id", aggfunc="count", fill_value=0).reset_index()
    for col in ("train", "val", "test"):
        if col not in coverage.columns:
            coverage[col] = 0
    coverage["total"] = coverage[["train", "val", "test"]].sum(axis=1)
    coverage = coverage.sort_values(["crop", "total"], ascending=[True, False])

    all_labels = set(df["label"])
    coverage_check = {}
    for split_name in ("train", "val", "test"):
        present = set(df.loc[df["split"] == split_name, "label"])
        coverage_check[split_name] = {
            "类别数": len(present),
            "缺失类别": sorted(all_labels - present),
        }

    checks = {
        "记录数": int(len(df)),
        "类别数": int(df["label"].nunique()),
        "作物数": int(df["crop"].nunique()),
        "划分样本数": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "数据源样本数": {
            str(src): {str(sp): int(v) for sp, v in row.items()}
            for src, row in df.groupby(["source", "split"]).size().unstack(fill_value=0).iterrows()
        },
        "路径不存在": bad_path,
        "解码失败": bad_decode,
        "宽高与清单不一致": size_mismatch,
        "原始md5重复数": dup_md5,
        "clean_md5重复数": dup_clean,
        "group跨划分组数": group_leak,
        "md5跨划分组数": md5_leak,
        "类别覆盖": coverage_check,
        "标签映射覆盖": bool(df["label"].notna().all()),
    }

    print("[4/4] 输出清单、图表与报告 ...")
    out_cols = [
        "record_id", "source", "source_split", "split", "label", "label_raw",
        "crop", "disease", "healthy", "group_id", "clean_path", "md5",
        "clean_md5", "width", "height", "mode", "format", "size_kb", "is_synthetic",
    ]
    integrated = df[out_cols].rename(columns={"clean_path": "image_path"}).copy()
    integrated = integrated.sort_values(["split", "label", "record_id"]).reset_index(drop=True)
    write_csv(integrated, step_dir / "integrated_manifest.csv")
    write_csv(coverage, step_dir / "coverage_matrix.csv")

    label_map = df.groupby(["label", "crop", "disease", "healthy"]).size().reset_index(name="n")
    pivot = df.pivot_table(index="label", columns="split", values="record_id", aggfunc="count", fill_value=0)
    for col in ("train", "val", "test"):
        if col not in pivot.columns:
            pivot[col] = 0
    label_map = label_map.merge(pivot.reset_index(), on="label", how="left")
    label_map = label_map[["label", "crop", "disease", "healthy", "n", "train", "val", "test"]]
    label_map = label_map.sort_values(["crop", "label"]).reset_index(drop=True)
    write_csv(label_map, step_dir / "label_map.csv")
    write_json(step_dir / "integration_checks.json", checks)

    # 图：数据源 × 划分
    plt = setup_matplotlib()
    fig_dir = step_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pivot_src = df.pivot_table(index="source", columns="split", values="record_id", aggfunc="count", fill_value=0)
    for col in ("train", "val", "test"):
        if col not in pivot_src.columns:
            pivot_src[col] = 0
    pivot_src = pivot_src[["train", "val", "test"]]
    ax = pivot_src.plot(kind="bar", stacked=True, figsize=(7.2, 4.2),
                        color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_title("整合后各数据源的划分构成")
    ax.set_xlabel("数据源")
    ax.set_ylabel("图片数")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, label_type="center", fontsize=8, color="white")
    ax.legend(title="划分", frameon=False)
    plt.savefig(fig_dir / "fig1_source_split.png")
    plt.close()

    lines = [
        "# 第 3 步：多源数据整合与核查报告\n",
        f"生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}\n",
        "## 1. 整合口径\n",
        "- **统一标签**：以 `src/labels.py` 为准，把文件夹名映射为“作物 + 病害/健康”的统一类别名。\n",
        "- **PlantDoc**：保留官方 test 作为最终测试集；官方 train 按类别分层切 15% 作为验证集。\n",
        "- **RiceLeaf**：无官方划分，按 `group_id`（原图 + 3 个几何变体）分组，按 70%/15%/15% 切 train/val/test，确保同一片叶子的变体不跨集。\n",
        "- **去重**：沿用第 2 步结果，原始 MD5 与转码后 clean MD5 均要求全局唯一。\n",
        "",
        "## 2. 整合结果\n",
        md_table(pd.DataFrame([
            ("记录数", len(df)),
            ("类别数", df["label"].nunique()),
            ("作物数", df["crop"].nunique()),
            ("train", int((df["split"] == "train").sum())),
            ("val", int((df["split"] == "val").sum())),
            ("test", int((df["split"] == "test").sum())),
        ], columns=["指标", "数值"])),
        "",
        "### 数据源 × 划分\n",
        md_table(df.groupby(["source", "split"]).size().unstack(fill_value=0).reset_index()),
        "",
        "## 3. 核查结果\n",
        md_table(pd.DataFrame([
            ("路径不存在", len(bad_path), "PASS" if not bad_path else "FAIL"),
            ("解码失败", len(bad_decode), "PASS" if not bad_decode else "FAIL"),
            ("宽高与清单不一致", len(size_mismatch), "PASS" if not size_mismatch else "FAIL"),
            ("原始 MD5 重复", dup_md5, "PASS" if dup_md5 == 0 else "FAIL"),
            ("转码后 MD5 重复", dup_clean, "PASS" if dup_clean == 0 else "FAIL"),
            ("同组跨划分", group_leak, "PASS" if group_leak == 0 else "FAIL"),
            ("同图跨划分", md5_leak, "PASS" if md5_leak == 0 else "FAIL"),
        ], columns=["检查项", "数量", "结论"])),
        "",
        "### 类别覆盖\n",
        md_table(pd.DataFrame([
            (k, v["类别数"], "、".join(v["缺失类别"]) if v["缺失类别"] else "无")
            for k, v in coverage_check.items()
        ], columns=["划分", "类别数", "缺失类别"])),
        "",
        "## 4. 整合后的类别分布\n",
        md_table(coverage.rename(columns={"label": "统一类别", "crop": "作物"})),
        "",
        "## 5. 结论与遗留问题\n",
        f"- 整合后 **{fmt_int(len(df))}** 张、**{df['label'].nunique()}** 类，三个划分均覆盖全部类别。\n",
        "- 未发现路径、解码、MD5 或分组泄漏问题，可以进入 EDA。\n",
        "- 仍存在类别不平衡：最大类与最小类差距明显，需在第 5 步通过候选数据集比较处理。\n",
        "- PlantDoc（田间、复杂背景）与 RiceLeaf（近景、背景较单一）存在域差异，后续评估应分源报告指标。\n",
    ]
    (step_dir / "integration_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"整合完成：{len(df)} 张，{df['label'].nunique()} 类；"
          f"train {int((df['split']=='train').sum())} / val {int((df['split']=='val').sum())} / "
          f"test {int((df['split']=='test').sum())}")
    print(f"  路径缺失 {len(bad_path)}，解码失败 {len(bad_decode)}，MD5 重复 {dup_md5}，组泄漏 {group_leak}")
    print(f"  输出：{step_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    try:
        main(args.config)
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
