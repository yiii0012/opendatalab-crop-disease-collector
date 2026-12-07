"""第 2 步：检查数据质量并按需清洗。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .common import (
    PROJECT_ROOT, data_dir, fmt_int, load_config, md5_file, md_table, open_rgb,
    out_dir, read_image_info, save_jpeg, slugify, write_csv, write_json,
)


def _priority(row: pd.Series) -> int:
    if row["source"] == "PlantDoc" and row["source_split"] == "train":
        return 0
    if row["source"] == "PlantDoc" and row["source_split"] == "test":
        return 1
    return 2


def deduplicate(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按原始 md5 去重：同标签保留一张，标签冲突整组删除。"""
    keep_idx: list[int] = []
    removed: list[dict] = []
    for md5, group in raw.groupby("md5", sort=False):
        if len(group) == 1:
            keep_idx.append(group.index[0])
            continue
        labels = sorted(group["label_raw"].unique())
        if len(labels) > 1:
            for _, row in group.iterrows():
                removed.append({
                    **row.to_dict(),
                    "remove_reason": "标签冲突",
                    "remove_detail": "同一文件对应多个标签：" + " / ".join(labels),
                })
            continue
        group = group.assign(_prio=group.apply(_priority, axis=1)).sort_values(["_prio", "path"])
        keep_idx.append(group.index[0])
        for _, row in group.iloc[1:].iterrows():
            removed.append({
                **row.to_dict(),
                "remove_reason": "重复文件",
                "remove_detail": f"同标签重复，保留 {group.iloc[0]['file_name']}",
            })
    return raw.loc[keep_idx].copy(), pd.DataFrame(removed)


def deduplicate_clean(clean: pd.DataFrame, removed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """转码后再按 clean_md5 去重：EXIF 不同但像素相同的图会在此暴露。"""
    keep_idx: list[int] = []
    extra: list[dict] = []
    for _, group in clean.groupby("clean_md5", sort=False):
        if len(group) == 1:
            keep_idx.append(group.index[0])
            continue
        labels = sorted(group["label_raw"].unique())
        if len(labels) > 1:
            for _, row in group.iterrows():
                extra.append({
                    **row.to_dict(),
                    "remove_reason": "转码后标签冲突",
                    "remove_detail": "转码后同一文件对应多个标签：" + " / ".join(labels),
                })
            continue
        group = group.assign(_prio=group.apply(_priority, axis=1)).sort_values(["_prio", "record_id"])
        keep_idx.append(group.index[0])
        for _, row in group.iloc[1:].iterrows():
            extra.append({
                **row.to_dict(),
                "remove_reason": "转码后重复",
                "remove_detail": f"转码后同标签重复，保留 {group.iloc[0]['record_id']}",
            })
    if extra:
        removed = pd.concat([removed, pd.DataFrame(extra)], ignore_index=True)
    return clean.loc[keep_idx].copy(), removed


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    step1 = out_dir(cfg, "step1")
    step_dir = out_dir(cfg, "step2")
    raw_path = step1 / "raw_manifest.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"缺少 {raw_path}，请先运行第 1 步")

    raw = pd.read_csv(raw_path, encoding="utf-8-sig")
    total_before = len(raw)
    raw = raw[raw["readable"] & (raw["md5"].astype(str) != "")].copy()
    print(f"[1/4] 读入 {total_before} 条，可读 {len(raw)} 条；开始去重 ...")

    kept, removed = deduplicate(raw)
    print(f"      去重后 {len(kept)} 条，删除 {len(removed)} 条")

    # 稀有类别：整类删除，不做合并（避免语义混淆）
    counts = kept.groupby(["label", "crop"]).size().reset_index(name="count")
    rare = counts[counts["count"] < cfg["clean_min_class"]].copy()
    if len(rare):
        rare_labels = set(rare["label"])
        rare_rows = kept[kept["label"].isin(rare_labels)].copy()
        for _, row in rare_rows.iterrows():
            removed = pd.concat([removed, pd.DataFrame([{
                **row.to_dict(),
                "remove_reason": "类别样本过少",
                "remove_detail": f"该类仅 {int(counts.loc[counts['label'] == row['label'], 'count'].iloc[0])} 张，低于阈值 {cfg['clean_min_class']}",
            }])], ignore_index=True)
        kept = kept[~kept["label"].isin(rare_labels)].copy()

    print(f"[2/4] 删除稀有类 {len(rare)} 个，剩余 {len(kept)} 条、{kept['label'].nunique()} 类")

    # 转码：EXIF 校正 -> RGB -> JPEG
    clean_root = data_dir(cfg, "clean", "images")
    rows = []
    print("[3/4] 统一转码为 RGB JPEG ...")
    for i, (_, row) in enumerate(kept.iterrows(), 1):
        src = Path(row["path"])
        split_slug = slugify(row["source_split"]) if str(row["source_split"]) not in ("", "nan") else "nosplit"
        out = clean_root / slugify(row["source"]) / split_slug / slugify(row["label"]) / (
            f"{str(row['md5'])[:10]}_{slugify(Path(row['file_name']).stem, 36)}.jpg"
        )
        im = open_rgb(src)
        save_jpeg(im, out, quality=95)
        info = read_image_info(out)
        rows.append({
            "record_id": f"{slugify(row['source'])}_{str(row['md5'])[:10]}",
            "source": row["source"],
            "source_split": row["source_split"] if str(row["source_split"]) != "nan" else "",
            "label_raw": row["label_raw"],
            "label": row["label"],
            "crop": row["crop"],
            "disease": row["disease"],
            "healthy": bool(row["healthy"]),
            "group_id": row["group_id"],
            "file_name": row["file_name"],
            "clean_path": out.relative_to(PROJECT_ROOT).as_posix(),
            "md5": row["md5"],
            "clean_md5": md5_file(out),
            "width": info["width"],
            "height": info["height"],
            "mode": info["mode"],
            "format": info["format"],
            "size_kb": round(out.stat().st_size / 1024, 1),
            "is_synthetic": False,
        })
        if i % 200 == 0 or i == len(kept):
            print(f"      {i}/{len(kept)}")

    clean = pd.DataFrame(rows)
    clean = clean.sort_values(["source", "source_split", "label", "file_name"]).reset_index(drop=True)

    before_post = len(clean)
    clean, removed = deduplicate_clean(clean, removed)
    print(f"      转码后二次去重：{before_post} -> {len(clean)} 条")

    # 前后对比
    before = raw.groupby(["label", "crop"]).size().rename("before")
    after = clean.groupby(["label", "crop"]).size().rename("after")
    removed_by_label = removed.groupby(["label", "crop"]).size().rename("removed") if len(removed) else pd.Series(dtype=int)
    compare = pd.concat([before, after, removed_by_label], axis=1).fillna(0).astype(int).reset_index()
    compare = compare.sort_values(["after", "label"], ascending=[False, True])

    print("[4/4] 输出清单与报告 ...")
    write_csv(clean, step_dir / "clean_manifest.csv")
    write_csv(removed, step_dir / "removed_records.csv")
    write_csv(compare, step_dir / "class_counts_before_after.csv")
    write_json(step_dir / "cleaning_summary.json", {
        "清洗前图片数": int(total_before),
        "清洗前可读图片数": int(len(raw)),
        "清洗前类别数": int(raw["label"].nunique()),
        "删除重复文件数": int(removed["remove_reason"].astype(str).str.contains("重复").sum()) if len(removed) else 0,
        "删除标签冲突文件数": int(removed["remove_reason"].astype(str).str.contains("冲突").sum()) if len(removed) else 0,
        "删除稀有类图片数": int((removed["remove_reason"] == "类别样本过少").sum()) if len(removed) else 0,
        "清洗后图片数": int(len(clean)),
        "清洗后类别数": int(clean["label"].nunique()),
        "清洗后作物数": int(clean["crop"].nunique()),
        "清洗后非RGB数": int((clean["mode"] != "RGB").sum()),
        "清洗后非JPEG数": int((clean["format"] != "JPEG").sum()),
        "清洗后重复clean_md5组数": int(clean["clean_md5"].duplicated().sum()),
        "删除原因分布": removed["remove_reason"].value_counts().to_dict() if len(removed) else {},
    })

    dup_detail = pd.DataFrame()
    if len(removed):
        dup_detail = removed[removed["remove_reason"].isin(["重复文件", "标签冲突"])][
            ["source", "label_raw", "file_name", "remove_reason", "remove_detail"]
        ].head(30)

    lines = [
        "# 第 2 步：数据质量检查与清洗报告\n",
        f"生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}\n",
        "## 1. 清洗前后总览\n",
        md_table(pd.DataFrame([
            ("图片数", len(raw), len(clean)),
            ("类别数", raw["label"].nunique(), clean["label"].nunique()),
            ("作物数", raw["crop"].nunique(), clean["crop"].nunique()),
        ], columns=["指标", "清洗前", "清洗后"])),
        "",
        "## 2. 处理规则\n",
        "1. **精确重复**：按原始文件 MD5 分组；同标签只保留一张（优先 PlantDoc train），其余删除。\n",
        "2. **标签冲突**：同一张图对应多个标签时，整组删除，不做主观裁决，避免把噪声带入训练。\n",
        "3. **稀有类别**：清洗后样本少于 "
        f"{cfg['clean_min_class']} 张的类别整类删除；本数据集仅 `Tomato spider mites` 触发。\n",
        "4. **统一转码**：EXIF 方向校正、透明底合成白底、CMYK/RGBA/L 全部转 RGB，保存为 JPEG（quality=95）。\n",
        "5. **不做缩放**：本步保留原始分辨率，224×224 的建模版本在最终数据集阶段生成。\n",
        "",
        "## 3. 删除明细\n",
        md_table(pd.DataFrame([
            ("重复文件（含转码后）", int(removed["remove_reason"].astype(str).str.contains("重复").sum()) if len(removed) else 0),
            ("标签冲突（含转码后）", int(removed["remove_reason"].astype(str).str.contains("冲突").sum()) if len(removed) else 0),
            ("类别样本过少", int((removed["remove_reason"] == "类别样本过少").sum()) if len(removed) else 0),
        ], columns=["原因", "删除张数"])),
        "",
    ]
    if len(dup_detail):
        lines += ["### 重复/冲突样例（前 30 条）\n", md_table(dup_detail), ""]

    lines += [
        "## 4. 清洗后类别分布（前 15 类）\n",
        md_table(compare.head(15)),
        "",
        "## 5. 结论\n",
        f"- 清洗后保留 **{fmt_int(len(clean))}** 张、**{clean['label'].nunique()}** 类、"
        f"**{clean['crop'].nunique()}** 种作物，全部为 RGB JPEG。\n",
        "- 清洗后 `clean_md5` 无重复，说明精确重复已清除；近重复（裁剪/旋转/水印）留到 EDA 阶段评估。\n",
        "- 水稻 480 张由 120 张原图各 3 个几何变体组成，`group_id` 已保留，下一步按组划分。\n",
    ]
    (step_dir / "cleaning_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"清洗完成：{len(raw)} -> {len(clean)} 张，{clean['label'].nunique()} 类")
    print(f"  删除：重复 {(removed['remove_reason'].astype(str).str.contains('重复').sum()) if len(removed) else 0}，"
          f"冲突 {(removed['remove_reason'].astype(str).str.contains('冲突').sum()) if len(removed) else 0}，"
          f"稀有类 {(removed['remove_reason'] == '类别样本过少').sum() if len(removed) else 0}")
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
