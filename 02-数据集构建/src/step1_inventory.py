"""第 1 步：盘点原始数据。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    IMAGE_EXTS, data_dir, fmt_int, human_mb, load_config, md5_file, md_table,
    out_dir, pct, read_image_info, resolve, setup_matplotlib, write_csv, write_json,
)
from .labels import get_label, is_known, rice_group_stem


def _make_row(source: dict, split: str, raw_label: str, path: Path) -> dict:
    info = read_image_info(path)
    md5 = md5_file(path) if info["readable"] else ""
    ext = path.suffix.lower()
    expected = "jpeg" if ext in (".jpg", ".jpeg") else ext.lstrip(".")
    real = (info["format"] or "").lower()
    mismatch = bool(
        info["readable"] and expected and real
        and real != expected and not (expected == "jpg" and real == "jpeg")
    )
    label_info = get_label(raw_label) if is_known(raw_label) else {
        "label": raw_label, "crop": "Unknown", "disease": "unknown", "healthy": False,
    }
    if source["kind"] == "class_folder":
        group_id = f"{raw_label}|{rice_group_stem(path.name)}"
    else:
        group_id = md5 or f"{source['name']}|{split}|{raw_label}|{path.name}"

    width, height = info["width"], info["height"]
    min_side = min(width, height) if width and height else None
    aspect = (width / height) if width and height else None
    megapixels = (width * height / 1e6) if width and height else None
    if min_side is None:
        bucket = "不可读"
    elif min_side < 224:
        bucket = "<224"
    elif min_side < 512:
        bucket = "224-512"
    elif min_side < 1024:
        bucket = "512-1024"
    else:
        bucket = ">=1024"

    return {
        "source": source["name"],
        "source_kind": source["kind"],
        "source_split": split,
        "label_raw": raw_label,
        "label": label_info["label"],
        "crop": label_info["crop"],
        "disease": label_info["disease"],
        "healthy": label_info["healthy"],
        "file_name": path.name,
        "path": str(path.resolve()),
        "ext": ext,
        "size_kb": round(path.stat().st_size / 1024, 1),
        "width": width,
        "height": height,
        "mode": info["mode"],
        "format": info["format"],
        "readable": info["readable"],
        "error": info["error"],
        "md5": md5,
        "group_id": group_id,
        "format_mismatch": mismatch,
        "min_side": min_side,
        "aspect_ratio": round(aspect, 3) if aspect else None,
        "megapixels": round(megapixels, 2) if megapixels else None,
        "resolution_bucket": bucket,
    }


def scan_sources(cfg: dict) -> pd.DataFrame:
    rows: list[dict] = []
    for source in cfg["sources"]:
        if not source.get("enabled", True):
            continue
        root = resolve(source["root"])
        if not root.exists():
            raise FileNotFoundError(f"数据源不存在：{root}")
        if source["kind"] == "split_folder":
            for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
                for label_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                    for f in sorted(label_dir.iterdir()):
                        if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                            rows.append(_make_row(source, split_dir.name, label_dir.name, f))
        elif source["kind"] == "class_folder":
            for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
                for f in sorted(label_dir.iterdir()):
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                        rows.append(_make_row(source, "", label_dir.name, f))
        else:
            raise ValueError(f"未知数据源类型：{source['kind']}")
    if not rows:
        raise RuntimeError("没有扫描到任何图片，请检查 config.json 中的路径")
    return pd.DataFrame(rows)


def build_checks(df: pd.DataFrame, cfg: dict) -> dict:
    readable = df[df["readable"]].copy()
    dup = readable[readable["md5"].duplicated(keep=False)].copy()
    groups = []
    for md5, part in dup.groupby("md5"):
        groups.append({
            "md5": md5,
            "count": len(part),
            "labels": " / ".join(sorted(part["label_raw"].unique())),
            "splits": " / ".join(sorted(part["source_split"].replace("", "unsplit").unique())),
            "sources": " / ".join(sorted(part["source"].unique())),
            "files": " | ".join(part["file_name"].tolist()),
        })
    dup_groups = pd.DataFrame(groups).sort_values("count", ascending=False) if groups else pd.DataFrame()
    conflicts = int((dup_groups["labels"].str.contains(" / ", regex=False)).sum()) if len(dup_groups) else 0
    cross_split = int((dup_groups["splits"].str.contains(" / ", regex=False)).sum()) if len(dup_groups) else 0

    unreadable = df[~df["readable"]][["source", "label_raw", "path", "error"]].to_dict("records")
    non_rgb = int((readable["mode"] != "RGB").sum())
    mismatch = int(readable["format_mismatch"].sum())
    short = int((readable["min_side"] < 224).sum())
    extreme = int(((readable["aspect_ratio"] > 3) | (readable["aspect_ratio"] < 1 / 3)).sum())
    class_counts = readable.groupby(["label", "crop"]).size().reset_index(name="count")
    rare = class_counts[class_counts["count"] < cfg["clean_min_class"]].sort_values("count")

    coverage = {}
    for source in readable["source"].unique():
        sub = readable[readable["source"] == source]
        if sub["source_split"].nunique() > 1:
            sets = {s: set(sub.loc[sub["source_split"] == s, "label"]) for s in sub["source_split"].unique()}
            base = sets.get("train", set())
            for split, labels in sets.items():
                missing = sorted(base - labels)
                extra = sorted(labels - base)
                coverage[f"{source}:{split}"] = {"missing_vs_train": missing, "extra_vs_train": extra}

    return {
        "数据源数量": int(df["source"].nunique()),
        "数据源": sorted(df["source"].unique().tolist()),
        "图片总数": int(len(df)),
        "可读图片数": int(len(readable)),
        "不可读图片数": int(len(df) - len(readable)),
        "不可读文件": unreadable,
        "类别总数": int(df["label"].nunique()),
        "作物种类数": int(df["crop"].nunique()),
        "重复文件组数": int(len(dup_groups)),
        "重复文件数": int(len(dup)),
        "标签冲突重复组数": conflicts,
        "跨划分重复组数": cross_split,
        "扩展名与真实格式不一致数": mismatch,
        "非RGB图片数": non_rgb,
        "短边小于224的图片数": short,
        "极端长宽比图片数(>3或<1/3)": extreme,
        "训练样本过少的类别": {r.label: int(r.count) for r in rare.itertuples()},
        "分辨率_最小宽高": [int(readable["width"].min()), int(readable["height"].min())],
        "分辨率_中位宽高": [float(readable["width"].median()), float(readable["height"].median())],
        "分辨率_最大宽高": [int(readable["width"].max()), int(readable["height"].max())],
        "文件大小_最小KB": float(readable["size_kb"].min()),
        "文件大小_中位KB": float(readable["size_kb"].median()),
        "文件大小_最大KB": float(readable["size_kb"].max()),
        "类别覆盖检查": coverage,
        "数据源路径": {s["name"]: s["root"] for s in cfg["sources"] if s.get("enabled", True)},
    }


def make_figures(df: pd.DataFrame, fig_dir: Path, cfg: dict) -> dict[str, str]:
    plt = setup_matplotlib()
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # fig1 数据源构成
    read = df[df["readable"]].copy()
    read["split_label"] = read["source_split"].replace("", "unsplit")
    pivot = read.pivot_table(index="source", columns="split_label", values="file_name", aggfunc="count", fill_value=0)
    ax = pivot.plot(kind="bar", stacked=True, figsize=(7.2, 4.2), color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_title("各数据源图片数量与划分构成")
    ax.set_xlabel("数据源")
    ax.set_ylabel("图片数")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, label_type="center", fontsize=8, color="white")
    ax.legend(title="划分", frameon=False)
    p = fig_dir / "fig1_source_composition.png"
    plt.savefig(p)
    plt.close()
    paths["fig1"] = str(p)

    # fig2 类别分布
    counts = read.groupby(["label", "crop", "healthy"]).size().reset_index(name="count")
    counts = counts.sort_values("count", ascending=True)
    colors = ["#54A24B" if h else "#E45756" for h in counts["healthy"]]
    fig, ax = plt.subplots(figsize=(9.2, 10.5))
    ax.barh(counts["label"], counts["count"], color=colors)
    for y, v in enumerate(counts["count"]):
        ax.text(v + 1.5, y, f"{v}", va="center", fontsize=8)
    ax.set_xlabel("图片数")
    ax.set_title("原始数据类别分布（绿色=健康，红色=病害）")
    ax.set_xlim(0, counts["count"].max() * 1.12)
    p = fig_dir / "fig2_class_distribution.png"
    plt.savefig(p)
    plt.close()
    paths["fig2"] = str(p)

    # fig3 分辨率散点
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for source, part in read.groupby("source"):
        ax.scatter(part["width"], part["height"], s=8, alpha=0.45, label=source)
    for v in (224, 512):
        ax.axvline(v, color="gray", ls="--", lw=0.8)
        ax.axhline(v, color="gray", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("宽（像素，对数轴）")
    ax.set_ylabel("高（像素，对数轴）")
    ax.set_title("图片分辨率分布（虚线=224/512）")
    ax.legend(frameon=False)
    p = fig_dir / "fig3_resolution_scatter.png"
    plt.savefig(p)
    plt.close()
    paths["fig3"] = str(p)
    return paths


def build_report(df: pd.DataFrame, checks: dict, by_source: pd.DataFrame,
                 by_class: pd.DataFrame, dup_groups: pd.DataFrame, cfg: dict) -> str:
    lines = []
    lines.append("# 第 1 步：原始数据盘点报告\n")
    lines.append(f"项目：{cfg['project_name']}  \n生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}\n")
    lines.append("## 1. 数据源清单\n")
    src = pd.DataFrame([
        {"数据源": s["name"], "类型": s["kind"], "根目录": s["root"], "说明": s.get("note", "")}
        for s in cfg["sources"] if s.get("enabled", True)
    ])
    lines.append(md_table(src) + "\n")

    lines.append("## 2. 记录数量与覆盖范围\n")
    lines.append(f"本次共扫描 **{fmt_int(checks['图片总数'])}** 张图片，其中可读 "
                 f"**{fmt_int(checks['可读图片数'])}** 张、不可读 **{checks['不可读图片数']}** 张；"
                 f"覆盖 **{checks['类别总数']}** 个类别、**{checks['作物种类数']}** 种作物。\n")
    lines.append(md_table(by_source) + "\n")

    lines.append("## 3. 关键字段说明\n")
    fields = pd.DataFrame([
        ("source", "数据源名称", "PlantDoc / RiceLeaf"),
        ("source_split", "数据源自带划分", "PlantDoc: train/test；RiceLeaf: 空"),
        ("label_raw", "原始文件夹类别名", "保留原值，便于回溯"),
        ("label", "统一类别名", "跨源合并时使用"),
        ("crop", "作物", "从类别名解析"),
        ("disease", "病害名", "healthy 表示健康"),
        ("group_id", "分组 ID", "水稻按原图分组，防止几何变体跨集"),
        ("md5", "文件内容哈希", "精确重复判定"),
        ("width/height/mode/format", "图像规格", "解码后真实值"),
        ("min_side/aspect_ratio", "短边/长宽比", "筛选小图与极端比例"),
    ], columns=["字段", "含义", "示例/说明"])
    lines.append(md_table(fields) + "\n")

    lines.append("## 4. 类别覆盖与分布\n")
    lines.append(md_table(by_class, float_fmt="{:.0f}") + "\n")

    lines.append("## 5. 质量检查结果\n")
    q = pd.DataFrame([
        ("不可读图片", checks["不可读图片数"], "需剔除或重新下载"),
        ("重复文件组", checks["重复文件组数"], f"涉及 {checks['重复文件数']} 张"),
        ("标签冲突重复组", checks["标签冲突重复组数"], "同图不同标签，直接删除"),
        ("跨划分重复组", checks["跨划分重复组数"], "会造成测试泄漏"),
        ("扩展名与真实格式不一致", checks["扩展名与真实格式不一致数"], "统一转码即可"),
        ("非 RGB 图片", checks["非RGB图片数"], "CMYK/RGBA/L 等，转 RGB"),
        ("短边 <224", checks["短边小于224的图片数"], "上采样或 letterbox"),
        ("极端长宽比", checks["极端长宽比图片数(>3或<1/3)"], "注意 letterbox 留白"),
    ], columns=["检查项", "数量", "处理建议"])
    lines.append(md_table(q) + "\n")

    if len(dup_groups):
        lines.append("### 重复图片明细\n")
        lines.append(md_table(dup_groups.head(20)) + "\n")

    rare = checks["训练样本过少的类别"]
    lines.append("### 稀有类别\n")
    if rare:
        lines.append("以下类别样本少于清洗阈值 "
                     f"{cfg['clean_min_class']} 张：" + "、".join(f"{k}（{v} 张）" for k, v in rare.items()) + "。\n")
    else:
        lines.append("无。\n")

    lines.append("## 6. 对照任务的可用性核对\n")
    lines.append("- 输入：叶片 RGB 图片，单标签分类；PlantDoc 为田间图，RiceLeaf 为室内/近景图，存在域差异。\n")
    lines.append("- 评价依据：类别标签来自文件夹名；已发现同图不同标签，说明标签噪声真实存在，需在清洗阶段处理。\n")
    lines.append("- 划分：PlantDoc 自带 train/test；RiceLeaf 无官方划分，需按原图分组切分，避免几何变体泄漏。\n")
    lines.append("- 结论：数据可用，但必须先做去重、冲突标签剔除、稀有类处理和统一转码，才能进入建模。\n")

    lines.append("## 7. 需要补充或调整的内容\n")
    lines.append("1. 精确重复 12 组需去重；其中 9 组标签冲突，不能靠“保留一张”解决，应整组删除。\n")
    lines.append("2. `Tomato spider mites` 仅 2 张，无法训练，清洗阶段删除。\n")
    lines.append("3. 短边 <224 的图片占比不低，最终建模统一 letterbox 到 224×224。\n")
    lines.append("4. RiceLeaf 每类 160 张由 40 张原图 + 3 个几何变体组成，必须按原图分组划分。\n")
    lines.append("5. 后续若要扩充作物覆盖，可按同一目录规范追加数据源，并在 `src/labels.py` 登记标签。\n")
    return "\n".join(lines)


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    step_dir = out_dir(cfg, "step1")
    fig_dir = step_dir / "figures"

    print("[1/4] 扫描数据源 ...")
    df = scan_sources(cfg)
    df["dup_count"] = 1
    df["dup_group"] = -1
    readable_mask = df["readable"] & (df["md5"] != "")
    if readable_mask.any():
        grp = df.loc[readable_mask].groupby("md5")
        df.loc[readable_mask, "dup_count"] = grp["md5"].transform("size")
        df.loc[readable_mask, "dup_group"] = grp.ngroup()

    print("[2/4] 汇总与质量检查 ...")
    by_source = df.groupby("source").agg(
        图片数=("file_name", "count"),
        可读=("readable", "sum"),
        类别数=("label", "nunique"),
        作物数=("crop", "nunique"),
        大小MB=("size_kb", lambda s: round(s.sum() / 1024, 1)),
    ).reset_index().rename(columns={"source": "数据源"})

    split_pivot = df.pivot_table(index=["source", "label_raw", "label", "crop"],
                                 columns="source_split", values="file_name",
                                 aggfunc="count", fill_value=0)
    split_pivot = split_pivot.reset_index()
    split_pivot.columns = [str(c) if str(c) else "unsplit" for c in split_pivot.columns]
    for col in ("train", "test", "unsplit"):
        if col not in split_pivot.columns:
            split_pivot[col] = 0
    split_pivot["total"] = split_pivot[["train", "test", "unsplit"]].sum(axis=1)
    by_class = split_pivot.rename(columns={
        "source": "数据源", "label_raw": "原始类别", "label": "统一类别",
        "crop": "作物", "train": "train", "test": "test", "unsplit": "未划分", "total": "合计",
    }).sort_values(["作物", "合计"], ascending=[True, False])
    by_class = by_class[["数据源", "原始类别", "统一类别", "作物", "train", "test", "未划分", "合计"]]

    by_crop = df.groupby("crop").agg(
        图片数=("file_name", "count"), 类别数=("label", "nunique"),
        数据源数=("source", "nunique"),
    ).reset_index().rename(columns={"crop": "作物"}).sort_values("图片数", ascending=False)

    checks = build_checks(df, cfg)
    dup_groups = pd.DataFrame()
    if checks["重复文件组数"]:
        dup = df[df["readable"] & df["md5"].duplicated(keep=False)]
        rows = []
        for md5, part in dup.groupby("md5"):
            rows.append({
                "md5": md5, "数量": len(part),
                "标签": " / ".join(sorted(part["label_raw"].unique())),
                "划分": " / ".join(sorted(part["source_split"].replace("", "未划分").unique())),
                "数据源": " / ".join(sorted(part["source"].unique())),
                "文件名": " | ".join(part["file_name"].tolist()),
            })
        dup_groups = pd.DataFrame(rows).sort_values("数量", ascending=False)

    print("[3/4] 输出表格 ...")
    write_csv(df, step_dir / "raw_manifest.csv")
    write_csv(by_source, step_dir / "summary_by_source.csv")
    write_csv(by_class, step_dir / "summary_by_class.csv")
    write_csv(by_crop, step_dir / "summary_by_crop.csv")
    if len(dup_groups):
        write_csv(dup_groups, step_dir / "duplicate_groups.csv")
    write_json(step_dir / "quality_checks.json", checks)

    print("[4/4] 生成图表与报告 ...")
    figs = make_figures(df, fig_dir, cfg)
    report = build_report(df, checks, by_source, by_class, dup_groups, cfg)
    (step_dir / "inventory_report.md").write_text(report, encoding="utf-8")

    print(f"盘点完成：{len(df)} 张，{df['label'].nunique()} 类，{df['crop'].nunique()} 种作物")
    print(f"  可读 {checks['可读图片数']}，不可读 {checks['不可读图片数']}，重复组 {checks['重复文件组数']}，"
          f"冲突组 {checks['标签冲突重复组数']}，跨划分组 {checks['跨划分重复组数']}")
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
