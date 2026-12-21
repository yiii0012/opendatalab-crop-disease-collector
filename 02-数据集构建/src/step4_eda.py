"""第 4 步：探索性数据分析（至少 5 个问题）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    PROJECT_ROOT, blur_score, dhash64, fmt_int, hsv_mean, load_config, md_table,
    out_dir, pct, resolve, setup_matplotlib, write_csv, write_json,
)


def compute_metrics(df: pd.DataFrame, step_dir: Path) -> pd.DataFrame:
    cache = step_dir / "eda_metrics.csv"
    if cache.exists():
        old = pd.read_csv(cache, encoding="utf-8-sig")
        if set(old["record_id"]) == set(df["record_id"]) and len(old) == len(df):
            print("      复用已有 eda_metrics.csv")
            return old
    rows = []
    for i, row in enumerate(df.itertuples(), 1):
        p = resolve(row.image_path)
        h, s, v = hsv_mean(p)
        rows.append({
            "record_id": row.record_id,
            "blur": round(blur_score(p), 2),
            "h_mean": round(h, 4),
            "s_mean": round(s, 4),
            "v_mean": round(v, 4),
            "dhash": str(dhash64(p)),
        })
        if i % 300 == 0 or i == len(df):
            print(f"      {i}/{len(df)}")
    metrics = pd.DataFrame(rows)
    write_csv(metrics, cache)
    return metrics


def near_duplicate_analysis(df: pd.DataFrame, step_dir: Path) -> dict:
    hashes = df["dhash"].astype(np.uint64).to_numpy()
    split_arr = df["split"].to_numpy()
    n = len(hashes)
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    min_dist = np.full(n, 999, dtype=np.int16)
    near_counts = {2: 0, 4: 0, 6: 0}
    cross_count = 0
    examples: list[dict] = []
    cols_all = np.arange(n)

    for start in range(0, n, 256):
        chunk = hashes[start:start + 256]
        xor = chunk[:, None] ^ hashes[None, :]
        bytes_view = xor.reshape(xor.shape[0], xor.shape[1], 1).view(np.uint8)
        dist = pop[bytes_view].sum(axis=2).astype(np.int16)
        rows = np.arange(start, start + len(chunk))
        dist[np.arange(len(chunk)), rows] = 999
        min_dist[start:start + len(chunk)] = dist.min(axis=1)

        upper = cols_all[None, :] > rows[:, None]
        split_diff = split_arr[rows][:, None] != split_arr[None, :]
        for t in near_counts:
            near_counts[t] += int(((dist <= t) & upper).sum())
        cross_mask = (dist <= 4) & upper & split_diff
        cross_count += int(cross_mask.sum())
        if len(examples) < 100:
            for r, c in np.argwhere(cross_mask)[: max(0, 100 - len(examples))]:
                i, j = start + int(r), int(c)
                examples.append({
                    "record_a": df.iloc[i]["record_id"],
                    "label_a": df.iloc[i]["label"],
                    "split_a": df.iloc[i]["split"],
                    "record_b": df.iloc[j]["record_id"],
                    "label_b": df.iloc[j]["label"],
                    "split_b": df.iloc[j]["split"],
                    "distance": int(dist[r, c]),
                })

    examples_df = pd.DataFrame(examples).sort_values("distance") if examples else pd.DataFrame()
    if len(examples_df):
        write_csv(examples_df, step_dir / "near_duplicates_cross_split.csv")

    return {
        "图片对_距离<=2": int(near_counts[2]),
        "图片对_距离<=4": int(near_counts[4]),
        "图片对_距离<=6": int(near_counts[6]),
        "跨划分近重复对_距离<=4": int(cross_count),
        "最小距离_中位": float(np.median(min_dist)),
        "最小距离_最小": int(min_dist.min()),
        "样例": examples_df.head(10).to_dict("records") if len(examples_df) else [],
        "_min_dist": min_dist,
    }


def make_figures(df: pd.DataFrame, step_dir: Path, near: dict) -> None:
    plt = setup_matplotlib()
    fig_dir = step_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # fig1 类别 × 划分
    pivot = df.pivot_table(index="label", columns="split", values="record_id",
                           aggfunc="count", fill_value=0)
    for c in ("train", "val", "test"):
        if c not in pivot.columns:
            pivot[c] = 0
    pivot = pivot[["train", "val", "test"]]
    pivot["total"] = pivot.sum(axis=1)
    pivot = pivot.sort_values("total", ascending=True)
    fig, ax = plt.subplots(figsize=(9.2, 10.5))
    left = np.zeros(len(pivot))
    colors = {"train": "#4C78A8", "val": "#F58518", "test": "#54A24B"}
    for split in ("train", "val", "test"):
        ax.barh(pivot.index, pivot[split], left=left, color=colors[split], label=split)
        left += pivot[split].to_numpy()
    for y, total in enumerate(pivot["total"]):
        ax.text(total + 2, y, f"{int(total)}", va="center", fontsize=8)
    ax.set_xlabel("图片数")
    ax.set_title("各类别样本量与划分（堆叠）")
    ax.legend(title="划分", frameon=False)
    ax.set_xlim(0, pivot["total"].max() * 1.12)
    plt.savefig(fig_dir / "fig1_class_split.png")
    plt.close()

    # fig2 作物构成
    crop = df.groupby(["crop", "healthy"]).size().unstack(fill_value=0)
    crop = crop.rename(columns={False: "病害", True: "健康"})
    for c in ("病害", "健康"):
        if c not in crop.columns:
            crop[c] = 0
    crop = crop[["病害", "健康"]]
    crop["total"] = crop.sum(axis=1)
    crop = crop.sort_values("total", ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    ax.barh(crop.index, crop["病害"], color="#E45756", label="病害")
    ax.barh(crop.index, crop["健康"], left=crop["病害"], color="#54A24B", label="健康")
    for y, total in enumerate(crop["total"]):
        ax.text(total + 3, y, f"{int(total)}", va="center", fontsize=8)
    ax.set_xlabel("图片数")
    ax.set_title("各作物的健康/病害样本构成")
    ax.legend(frameon=False)
    ax.set_xlim(0, crop["total"].max() * 1.12)
    plt.savefig(fig_dir / "fig2_crop_composition.png")
    plt.close()

    # fig3 分辨率
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for source, part in df.groupby("source"):
        ax.scatter(part["width"], part["height"], s=8, alpha=0.4, label=source)
    for v in (224, 512):
        ax.axvline(v, color="gray", ls="--", lw=0.8)
        ax.axhline(v, color="gray", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("宽（像素，对数轴）")
    ax.set_ylabel("高（像素，对数轴）")
    ax.set_title("图片分辨率分布（虚线=224/512）")
    ax.legend(frameon=False)
    plt.savefig(fig_dir / "fig3_resolution.png")
    plt.close()

    # fig4 清晰度
    crops = sorted(df["crop"].unique())
    data = [df.loc[df["crop"] == c, "blur"].to_numpy() for c in crops]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.boxplot(data, tick_labels=crops, showfliers=False)
    ax.set_ylabel("拉普拉斯方差（越大越清晰）")
    ax.set_title("各作物图片清晰度分布（去除离群点）")
    ax.tick_params(axis="x", rotation=35)
    plt.savefig(fig_dir / "fig4_blur_by_crop.png")
    plt.close()

    # fig5 颜色/亮度域分布
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    colors = {"PlantDoc": "#4C78A8", "RiceLeaf": "#E45756"}
    for source, part in df.groupby("source"):
        ax.scatter(part["s_mean"], part["v_mean"], s=10, alpha=0.35,
                   color=colors.get(source, "gray"), label=source)
        ax.scatter(part["s_mean"].mean(), part["v_mean"].mean(), s=120, marker="X",
                   color=colors.get(source, "gray"), edgecolor="black", zorder=5)
    ax.set_xlabel("平均饱和度 S")
    ax.set_ylabel("平均亮度 V")
    ax.set_title("颜色/亮度分布（X=各数据源均值）")
    ax.legend(frameon=False)
    plt.savefig(fig_dir / "fig5_color_domain.png")
    plt.close()

    # fig6 近重复最小距离
    min_dist = near["_min_dist"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.hist(min_dist, bins=np.arange(0, 25) - 0.5, color="#4C78A8", edgecolor="white")
    ax.axvline(4, color="#E45756", ls="--", label="阈值 4")
    ax.set_xlabel("每张图到最近图片的 dHash 汉明距离")
    ax.set_ylabel("图片数")
    ax.set_title("近重复筛查：最近邻距离分布")
    ax.legend(frameon=False)
    plt.savefig(fig_dir / "fig6_near_duplicate.png")
    plt.close()


def build_report(df: pd.DataFrame, metrics: pd.DataFrame, near: dict, cfg: dict) -> tuple[str, dict]:
    m = df.copy()
    m["short_side"] = m[["width", "height"]].min(axis=1)
    m["aspect"] = m["width"] / m["height"]

    train = m[m["split"] == "train"]
    class_counts = train["label"].value_counts()
    imbalance = float(class_counts.max() / class_counts.min()) if len(class_counts) else 0
    small_classes = class_counts[class_counts < cfg["candidate_min_class"]]

    crop = m.groupby("crop").agg(
        图片数=("record_id", "count"),
        类别数=("label", "nunique"),
        健康=("healthy", lambda s: int(s.sum())),
    ).reset_index()
    crop["病害"] = crop["图片数"] - crop["健康"]
    crop = crop.sort_values("图片数", ascending=False)

    q10 = float(m["blur"].quantile(0.10))
    blur_source = m.groupby("source")["blur"].agg(["median", "mean", "count"]).reset_index()
    blur_bottom = m.groupby("label")["blur"].median().sort_values().head(5)

    hsv_source = m.groupby("source")[["h_mean", "s_mean", "v_mean"]].mean().reset_index()
    centroid_dist = {}
    sources = hsv_source["source"].tolist()
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            a = hsv_source.iloc[i][["h_mean", "s_mean", "v_mean"]].to_numpy(dtype=float)
            b = hsv_source.iloc[j][["h_mean", "s_mean", "v_mean"]].to_numpy(dtype=float)
            centroid_dist[f"{sources[i]} vs {sources[j]}"] = round(float(np.linalg.norm(a - b)), 4)

    answers = {
        "图片总数": int(len(m)),
        "类别数": int(m["label"].nunique()),
        "作物数": int(m["crop"].nunique()),
        "训练集类别数": int(train["label"].nunique()),
        "训练集最大类": [str(class_counts.idxmax()), int(class_counts.max())],
        "训练集最小类": [str(class_counts.idxmin()), int(class_counts.min())],
        "训练集不平衡比": round(imbalance, 2),
        "训练集少于50张的类别数": int(len(small_classes)),
        "训练集少于50张的类别": {str(k): int(v) for k, v in small_classes.items()},
        "分辨率最小宽高": [int(m["width"].min()), int(m["height"].min())],
        "分辨率中位宽高": [float(m["width"].median()), float(m["height"].median())],
        "分辨率最大宽高": [int(m["width"].max()), int(m["height"].max())],
        "短边小于224": int((m["short_side"] < 224).sum()),
        "短边小于224占比": round(pct((m["short_side"] < 224).sum(), len(m)), 2),
        "极端长宽比": int(((m["aspect"] > 3) | (m["aspect"] < 1 / 3)).sum()),
        "清晰度中位": round(float(m["blur"].median()), 2),
        "清晰度P10": round(q10, 2),
        "清晰度低于P10张数": int((m["blur"] < q10).sum()),
        "清晰度最低类别Top5": {str(k): round(float(v), 2) for k, v in blur_bottom.items()},
        "近重复": {k: v for k, v in near.items() if not k.startswith("_")},
        "颜色源均值": hsv_source.round(4).to_dict("records"),
        "颜色源中心距离": centroid_dist,
    }

    lines = [
        "# 第 4 步：探索性数据分析报告\n",
        f"生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}\n",
        f"分析对象：整合后的 {fmt_int(len(m))} 张图片、{m['label'].nunique()} 类、{m['crop'].nunique()} 种作物。\n",
        "## 问题 1：类别分布是否均衡？\n",
        f"- 训练集最大类为 **{class_counts.idxmax()}（{fmt_int(class_counts.max())} 张）**，"
        f"最小类为 **{class_counts.idxmin()}（{fmt_int(class_counts.min())} 张）**，不平衡比 **{imbalance:.2f}:1**。\n",
        f"- 训练集少于 {cfg['candidate_min_class']} 张的类别有 **{len(small_classes)}** 个："
        + ("、".join(f"{k}（{v}）" for k, v in small_classes.items()) if len(small_classes) else "无") + "。\n",
        "- 若直接训练，多数类会主导损失，少数类召回率偏低；需要在候选数据集中做筛选、欠采样或增强。\n",
        "\n![类别分布](figures/fig1_class_split.png)\n",
        "## 问题 2：作物层面的结构如何？\n",
        md_table(crop.rename(columns={"crop": "作物"})),
        "",
        "- 番茄类别最多、样本量最大，是主要的细粒度分类难点；水稻 3 类各 160 张，来自另一数据源，分布最均衡。\n",
        "- 苹果、樱桃、大豆等作物类别少、样本少，若按作物拆分评估，单作物模型会不稳定。\n",
        "\n![作物构成](figures/fig2_crop_composition.png)\n",
        "## 问题 3：图像规格是否满足 224×224 输入？\n",
        f"- 宽度 {int(m['width'].min())}–{int(m['width'].max())}，高度 {int(m['height'].min())}–{int(m['height'].max())}；"
        f"中位 {int(m['width'].median())}×{int(m['height'].median())}。\n",
        f"- 短边 <224 的图片 **{int((m['short_side'] < 224).sum())} 张（{pct((m['short_side'] < 224).sum(), len(m)):.1f}%）**，"
        f"极端长宽比（>3 或 <1/3）**{int(((m['aspect'] > 3) | (m['aspect'] < 1 / 3)).sum())} 张**。\n",
        "- 结论：不能直接 resize 到 224×224（细长叶片会被压扁），最终采用 letterbox 等比缩放 + 白边填充。\n",
        "\n![分辨率](figures/fig3_resolution.png)\n",
        "## 问题 4：清晰度是否存在明显问题？\n",
        f"- 全量拉普拉斯方差中位数 **{m['blur'].median():.1f}**，P10 为 **{q10:.1f}**；低于 P10 的 "
        f"**{int((m['blur'] < q10).sum())} 张**可视为相对模糊。\n",
        "- 各数据源中位数：" + "；".join(
            f"{r.source} {r['median']:.1f}" for _, r in blur_source.iterrows()) + "。\n",
        "- 模糊主要来自田间远景、失焦和低分辨率原图；最终统一 letterbox 后仍模糊的样本建议在训练时做强增强或按置信度学习处理。\n",
        "\n![清晰度](figures/fig4_blur_by_crop.png)\n",
        "## 问题 5：颜色/亮度是否存在数据源域差异？\n",
        "- 各源 HSV 均值：\n",
        md_table(hsv_source.rename(columns={"source": "数据源", "h_mean": "H", "s_mean": "S", "v_mean": "V"}), float_fmt="{:.3f}"),
        "",
        "- 源中心距离（HSV 均值空间的欧氏距离）：" + "；".join(f"{k} = {v}" for k, v in centroid_dist.items()) + "。\n",
        "- 结论：PlantDoc 田间图背景杂、光照变化大；RiceLeaf 近景、背景单一。两者存在明显域差异，"
        "混合训练时应分源报告指标，必要时做颜色抖动或域适应。\n",
        "\n![颜色分布](figures/fig5_color_domain.png)\n",
        "## 问题 6：是否存在近重复与跨集泄漏风险？\n",
        f"- 精确重复已在第 2 步清除（clean_md5 重复 0）。\n",
        f"- dHash 近重复（距离≤4）共 **{near['图片对_距离<=4']} 对**，其中跨 train/val/test 的 **{near['跨划分近重复对_距离<=4']} 对**；"
        f"距离≤2 的 **{near['图片对_距离<=2']} 对**。\n",
        f"- 每张图到最近邻的距离中位数 **{near['最小距离_中位']:.0f}**，最小 **{near['最小距离_最小']}**。\n",
        "- 这些近重复多来自同一叶片的不同裁剪/角度/翻转，未必是同一文件；未自动删除，避免误删不同叶片。"
        "若跨集近重复对集中在某些类别，建议在最终数据集中按 `group_id` 合并或人工复核。\n",
        "\n![近重复](figures/fig6_near_duplicate.png)\n",
        "## 对建模的直接影响\n",
        "1. 类别不平衡 + 小样本类：最终数据集应对训练集做增强或上限采样，验证/测试保持真实分布。\n",
        "2. 分辨率差异大：统一 letterbox 224，不做拉伸。\n",
        "3. 域差异：混合源训练时按源分层评估，避免模型只学到背景。\n",
        "4. 近重复：按 `group_id` 划分已阻断水稻几何变体泄漏；PlantDoc 近重复需在最终核验中继续监控。\n",
        "5. 模糊图：保留但标记，训练时可用较强增强，评估时单独统计模糊子集。\n",
    ]
    return "\n".join(lines), answers


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    step3 = out_dir(cfg, "step3")
    step_dir = out_dir(cfg, "step4")
    src = step3 / "integrated_manifest.csv"
    if not src.exists():
        raise FileNotFoundError(f"缺少 {src}，请先运行第 3 步")

    df = pd.read_csv(src, encoding="utf-8-sig")
    print(f"[1/3] 计算清晰度/颜色/哈希指标（{len(df)} 张）...")
    metrics = compute_metrics(df, step_dir)
    df = df.merge(metrics, on="record_id", how="left")

    print("[2/3] 近重复筛查 ...")
    near = near_duplicate_analysis(df, step_dir)
    print(f"      距离≤4 的对：{near['图片对_距离<=4']}，跨划分：{near['跨划分近重复对_距离<=4']}")

    print("[3/3] 生成图表与报告 ...")
    make_figures(df, step_dir, near)
    report, answers = build_report(df, metrics, near, cfg)
    (step_dir / "eda_report.md").write_text(report, encoding="utf-8")
    write_json(step_dir / "eda_answers.json", answers)

    print(f"EDA 完成：{len(df)} 张，{df['label'].nunique()} 类")
    print(f"  不平衡比 {answers['训练集不平衡比']}，短边<224 {answers['短边小于224']} 张，"
          f"近重复对≤4 {near['图片对_距离<=4']}")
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
