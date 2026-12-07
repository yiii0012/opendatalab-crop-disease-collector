"""第 5 步：构建并比较至少 5 套候选数据集。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

from .common import (
    PROJECT_ROOT, data_dir, fmt_int, load_config, md5_file, md_table, open_rgb,
    out_dir, read_image_info, resolve, save_jpeg, setup_matplotlib, slugify,
    write_csv, write_json,
)
from .step3_integrate import build_splits


def load_integrated(cfg: dict) -> pd.DataFrame:
    p = out_dir(cfg, "step3") / "integrated_manifest.csv"
    if not p.exists():
        raise FileNotFoundError(f"缺少 {p}，请先运行第 3 步")
    return pd.read_csv(p, encoding="utf-8-sig")


def load_raw(cfg: dict) -> pd.DataFrame:
    p = out_dir(cfg, "step1") / "raw_manifest.csv"
    if not p.exists():
        raise FileNotFoundError(f"缺少 {p}，请先运行第 1 步")
    raw = pd.read_csv(p, encoding="utf-8-sig")
    raw = raw[raw["readable"]].copy()
    raw["source_split"] = raw["source_split"].fillna("").astype(str)
    raw["split"] = build_splits(raw, cfg)
    raw["record_id"] = raw["source"].map(slugify) + "_" + raw["md5"].astype(str).str[:10]
    raw["image_path"] = raw["path"]
    raw["clean_md5"] = raw["md5"]
    raw["is_synthetic"] = False
    raw["group_id"] = raw["group_id"].astype(str)
    return raw


def summarize(name: str, df: pd.DataFrame, note: str) -> dict:
    train = df[df["split"] == "train"]
    counts = train["label"].value_counts()
    dup_groups = df[df["md5"].duplicated(keep=False)].groupby("md5").ngroups if df["md5"].notna().any() else 0
    cross_md5 = int((df.groupby("md5")["split"].nunique() > 1).sum()) if df["md5"].notna().any() else 0
    cross_group = int((df.groupby("group_id")["split"].nunique() > 1).sum())
    sizes = df[["width", "height"]].dropna().drop_duplicates()
    return {
        "候选集": name,
        "类别数": int(df["label"].nunique()),
        "总样本": int(len(df)),
        "训练": int((df["split"] == "train").sum()),
        "验证": int((df["split"] == "val").sum()),
        "测试": int((df["split"] == "test").sum()),
        "训练最小类": int(counts.min()) if len(counts) else 0,
        "训练最大类": int(counts.max()) if len(counts) else 0,
        "不平衡比": round(counts.max() / counts.min(), 2) if len(counts) and counts.min() else 0,
        "重复图片组": int(dup_groups),
        "跨集重复组": cross_md5,
        "同组跨集": cross_group,
        "合成样本": int(df["is_synthetic"].sum()),
        "分辨率规格数": int(len(sizes)),
        "说明": note,
    }


def cap_train(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """按 group 采样，训练集每类最多 cap 张，避免切散水稻变体。"""
    rng = np.random.default_rng(seed)
    keep_idx: list[int] = []
    for _, part in df[df["split"] == "train"].groupby("label"):
        if len(part) <= cap:
            keep_idx.extend(part.index.tolist())
            continue
        groups = list(part.groupby("group_id"))
        rng.shuffle(groups)
        count = 0
        for _, group in groups:
            if count + len(group) <= cap:
                keep_idx.extend(group.index.tolist())
                count += len(group)
        if count == 0 and groups:
            keep_idx.extend(groups[0][1].index.tolist())
    keep = set(keep_idx)
    train = df[(df["split"] == "train") & df.index.isin(keep)]
    rest = df[df["split"] != "train"]
    return pd.concat([train, rest], ignore_index=True)


def subsample_small(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """小样本模式：每个划分、每个类别按 group 采样到上限，控制对比规模。"""
    caps = {
        "train": cfg["small_train_cap"],
        "val": cfg["small_val_cap"],
        "test": cfg["small_test_cap"],
    }
    rng = np.random.default_rng(cfg["seed"] + 7)
    keep: list[int] = []
    for split, cap in caps.items():
        part = df[df["split"] == split]
        for _, lp in part.groupby("label"):
            if len(lp) <= cap:
                keep.extend(lp.index.tolist())
                continue
            groups = list(lp.groupby("group_id"))
            rng.shuffle(groups)
            count = 0
            chosen: list[int] = []
            for _, group in groups:
                if count + len(group) <= cap:
                    chosen.extend(group.index.tolist())
                    count += len(group)
            if not chosen and groups:
                chosen = groups[0][1].index.tolist()
            keep.extend(chosen)
    return df.loc[sorted(set(keep))].copy()


def augment_one(src: Path, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    im = open_rgb(src)
    angle = float(rng.uniform(-20, 20))
    im = im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if rng.random() < 0.5:
        im = ImageOps.mirror(im)
    im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(0.85, 1.15)))
    im = ImageEnhance.Contrast(im).enhance(float(rng.uniform(0.85, 1.15)))
    im = ImageEnhance.Color(im).enhance(float(rng.uniform(0.90, 1.10)))
    return im


def augment_to_target(df: pd.DataFrame, target: int, cfg: dict) -> pd.DataFrame:
    """只增强训练集，验证/测试保持真实样本。"""
    rng = np.random.default_rng(cfg["seed"])
    train = df[df["split"] == "train"]
    rest = df[df["split"] != "train"]
    extra_rows: list[dict] = []
    aug_root = data_dir(cfg, "augmented")
    for label, part in train.groupby("label"):
        need = max(0, target - len(part))
        if need == 0:
            continue
        sources = part.to_dict("records")
        for k in range(need):
            src = sources[k % len(sources)]
            seed = int(rng.integers(0, 2**31 - 1))
            out = aug_root / slugify(label) / f"{src['record_id']}_aug{k + 1:03d}.jpg"
            im = augment_one(resolve(src["image_path"]), seed)
            save_jpeg(im, out, quality=92)
            info = read_image_info(out)
            extra_rows.append({
                **{c: src[c] for c in [
                    "source", "source_split", "label", "label_raw", "crop", "disease",
                    "healthy", "width", "height", "mode", "format",
                ]},
                "record_id": f"{src['record_id']}_aug{k + 1:03d}",
                "split": "train",
                "group_id": f"{src['group_id']}_aug{k + 1:03d}",
                "image_path": out.relative_to(PROJECT_ROOT).as_posix(),
                "md5": md5_file(out),
                "clean_md5": md5_file(out),
                "size_kb": round(out.stat().st_size / 1024, 1),
                "is_synthetic": True,
            })
    aug = pd.DataFrame(extra_rows)
    return pd.concat([train, aug, rest], ignore_index=True) if len(aug) else df.copy()


def make_figure(cands: dict[str, pd.DataFrame], step_dir: Path) -> None:
    plt = setup_matplotlib()
    fig_dir = step_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = list(cands)
    fig, axes = plt.subplots(len(names), 1, figsize=(8.6, 3.0 * len(names)), sharex=False)
    for ax, name in zip(axes, names):
        counts = cands[name][cands[name]["split"] == "train"]["label"].value_counts().sort_values()
        ax.barh(counts.index, counts.values, color="#4C78A8")
        ax.set_title(f"{name}（{len(counts)} 类，训练 {counts.sum()} 张）", fontsize=10)
        ax.set_xlim(0, max(counts.max() * 1.15, 10))
        ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    plt.savefig(fig_dir / "fig_candidate_train_counts.png")
    plt.close()


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    step_dir = out_dir(cfg, "step5")
    integrated_all = load_integrated(cfg)
    # 最终范围以用户提供的 PlantDoc 为准；RiceLeaf 仅在第 1-4 步作为多源整合与域差异的对照源。
    integrated = integrated_all[integrated_all["source"] == "PlantDoc"].copy()

    print("[1/5] 构建 C1 原始小样基线 ...")
    raw = load_raw(cfg)
    raw = raw[raw["source"] == "PlantDoc"].copy()
    c1 = subsample_small(raw, cfg)

    print("[2/5] 构建 C2 清洗小样 ...")
    c2 = subsample_small(integrated, cfg)

    print(f"[3/5] 构建 C3 核心类小样（总样本>={cfg['c3_min_total']}）...")
    total_counts = integrated["label"].value_counts()
    keep_labels = set(total_counts[total_counts >= cfg["c3_min_total"]].index)
    dropped = sorted(set(integrated["label"]) - keep_labels)
    c3 = subsample_small(integrated[integrated["label"].isin(keep_labels)], cfg)

    print(f"[4/5] 构建 C4 训练集上限 {cfg['c4_train_cap']} ...")
    c4 = cap_train(c3, cfg["c4_train_cap"], cfg["seed"])

    print(f"[5/5] 构建 C5 训练集增强到 {cfg['c5_train_target']} ...")
    aug_root = data_dir(cfg, "augmented")
    if aug_root.exists():
        import shutil
        shutil.rmtree(aug_root)
    c5 = augment_to_target(c3, cfg["c5_train_target"], cfg)

    cands = {
        "C1_原始小样": c1,
        "C2_清洗小样": c2,
        "C3_核心类小样": c3,
        "C4_均衡上限": c4,
        "C5_增强补齐": c5,
    }
    notes = {
        "C1_原始小样": "小样抽样，未去重、含标签冲突与稀有类",
        "C2_清洗小样": "小样抽样，去重、冲突剔除、统一 RGB JPEG",
        "C3_核心类小样": f"小样抽样 + 删除总样本<{cfg['c3_min_total']} 的类别：" + "、".join(dropped),
        "C4_均衡上限": f"在 C3 上训练集每类按 group 采样至最多 {cfg['c4_train_cap']} 张",
        "C5_增强补齐": f"在 C3 上仅训练集离线增强到每类 {cfg['c5_train_target']} 张",
    }

    rows = []
    cand_dir = step_dir / "candidates"
    if cand_dir.exists():
        for old in cand_dir.glob("*.csv"):
            old.unlink()
    for name, df in cands.items():
        rows.append(summarize(name, df, notes[name]))
        write_csv(df, step_dir / "candidates" / f"{name}.csv")
    comparison = pd.DataFrame(rows)
    write_csv(comparison, step_dir / "comparison.csv")
    write_json(step_dir / "candidate_meta.json", {
        "dropped_labels_c3": dropped,
        "counts": {k: int(len(v)) for k, v in cands.items()},
        "classes": {k: int(v["label"].nunique()) for k, v in cands.items()},
    })

    make_figure(cands, step_dir)

    lines = [
        "# 第 5 步：候选数据集构建与比较\n",
        f"生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}\n",
        f"**范围说明**：最终建模范围以用户提供的 PlantDoc 为准；RiceLeaf 仅在第 1–4 步作为多源整合与域差异对照源，"
        f"不进入候选与最终数据集。所有候选均按小样本模式抽样：train≤{cfg['small_train_cap']}、"
        f"val≤{cfg['small_val_cap']}、test≤{cfg['small_test_cap']}（每类、按 group 采样）。\n",
        "## 1. 候选方案定义\n",
        "| 方案 | 处理 | 目的 |",
        "|---|---|---|",
        "| C1 原始小样 | 小样抽样，保留重复、冲突标签和稀有类 | 量化“不清洗”的代价 |",
        "| C2 清洗小样 | 小样抽样 + 去重、冲突剔除、统一 RGB JPEG | 干净但保留全部类别 |",
        f"| C3 核心类小样 | 在 C2 上删除总样本 <{cfg['c3_min_total']} 的类别 | 保证验证/测试每类有足够真实样本 |",
        f"| C4 均衡上限 | 在 C3 上把训练集每类按 group 采样到 ≤{cfg['c4_train_cap']} | 进一步压缩规模、更均衡 |",
        f"| C5 增强补齐 | 在 C3 上仅对训练集做离线增强到每类 {cfg['c5_train_target']} | 保留真实样本并补足少数类 |",
        "",
        "## 2. 量化比较\n",
        md_table(comparison),
        "",
        "## 3. 关键差异\n",
        f"- C3 删除的类别：{'、'.join(dropped) if dropped else '无'}。这些类总样本不足 {cfg['c3_min_total']} 张，"
        "继续保留会让验证指标剧烈波动；若项目必须识别这些类别，应补采而不是硬训。\n",
        f"- C1 有 **{comparison.loc[0, '重复图片组']}** 组重复、**{comparison.loc[0, '跨集重复组']}** 组跨集重复，"
        "测试指标会虚高，不能作为最终方案。\n",
        "- 小样模式下 C2/C3 的训练集已被上限拉平，C4 与 C3 的差别主要是规模；C5 引入合成样本。\n",
        "- C5 的合成样本只进入训练集，验证/测试仍为真实图片，避免“合成样本泄漏到评估”。\n",
        "",
        "## 4. 结论\n",
        "- 从数据质量看，C2 是第一个“可用”的版本；C3 解决了小样本类评估不稳定的问题。\n",
        "- C3 为真实样本、类别覆盖与规模折中最好的版本，推荐进入第 6 步作为最终数据集。\n",
        "- C4 保留为“更小规模”备选，C5 保留为“需要增强时”的备选；二者与 C3 共用同一验证/测试口径。\n",
        "\n![候选集训练分布](figures/fig_candidate_train_counts.png)\n",
    ]
    (step_dir / "candidates_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("候选集构建完成：")
    for r in rows:
        print(f"  {r['候选集']}: {r['类别数']} 类, {r['总样本']} 张, "
              f"train {r['训练']} / val {r['验证']} / test {r['测试']}, 不平衡 {r['不平衡比']}")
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

