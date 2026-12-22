"""第 7 步：保存并核验最终数据集。"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

from .common import (
    PROJECT_ROOT, data_dir, fmt_int, load_config, md_table, out_dir, read_image_info,
    resolve, write_csv, write_json,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    step_dir = out_dir(cfg, "step7")
    final_root = data_dir(cfg, "final")
    manifest = pd.read_csv(final_root / "manifest.csv", encoding="utf-8-sig")
    splits = pd.read_csv(final_root / "splits.csv", encoding="utf-8-sig")
    label_map = pd.read_csv(final_root / "label_map.csv", encoding="utf-8-sig")

    print("[1/3] 核验最终数据集 ...")
    bad_path, bad_decode, bad_size, bad_mode = [], [], [], []
    for row in manifest.itertuples():
        p = resolve(row.image_path)
        if not p.exists():
            bad_path.append(row.record_id)
            continue
        info = read_image_info(p)
        if not info["readable"]:
            bad_decode.append(row.record_id)
        elif (info["width"], info["height"]) != (cfg["final_size"], cfg["final_size"]):
            bad_size.append(row.record_id)
        elif info["mode"] != "RGB":
            bad_mode.append(row.record_id)

    dup_final = int(manifest["md5_final"].duplicated().sum())
    dup_orig = int(manifest["md5_orig"].duplicated().sum())
    group_leak = int((manifest.groupby("group_id")["split"].nunique() > 1).sum())
    md5_leak = int((manifest.groupby("md5_orig")["split"].nunique() > 1).sum())
    coverage = {}
    for sp in ("train", "val", "test"):
        present = set(manifest.loc[manifest["split"] == sp, "label"])
        coverage[sp] = sorted(set(manifest["label"]) - present)
    split_counts = manifest["split"].value_counts().to_dict()
    splits_sum = {c: int(splits[c].sum()) for c in ("train", "val", "test")}
    counts_match = all(int(split_counts.get(c, 0)) == splits_sum[c] for c in splits_sum)
    label_match = set(manifest["label"]) == set(label_map["label"])
    synthetic = int(manifest["is_synthetic"].sum())

    checks = {
        "记录数": int(len(manifest)),
        "类别数": int(manifest["label"].nunique()),
        "划分数量": {str(k): int(v) for k, v in split_counts.items()},
        "与splits表一致": bool(counts_match),
        "与label_map一致": bool(label_match),
        "路径缺失": bad_path,
        "解码失败": bad_decode,
        "尺寸非224": bad_size,
        "非RGB": bad_mode,
        "最终md5重复": dup_final,
        "原始md5重复": dup_orig,
        "group跨划分": group_leak,
        "原始md5跨划分": md5_leak,
        "划分缺失类别": coverage,
        "合成样本数": synthetic,
        "全部224x224": not bad_size,
        "全部RGB": not bad_mode,
    }
    passed = (
        not bad_path and not bad_decode and not bad_size and not bad_mode
        and dup_final == 0 and dup_orig == 0 and group_leak == 0 and md5_leak == 0
        and counts_match and label_match and synthetic == 0
        and all(not v for v in coverage.values())
    )
    checks["总体结论"] = "PASS" if passed else "FAIL"

    print("[2/3] 生成校验和 ...")
    lines = []
    for rel in ["manifest.csv", "label_map.csv", "splits.csv", "dataset_card.md"]:
        p = final_root / rel
        lines.append(f"{sha256(p)}  data/final/{rel}")
    for row in manifest.itertuples():
        p = resolve(row.image_path)
        lines.append(f"{sha256(p)}  {row.image_path}")
    (step_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[3/3] 写核验报告 ...")
    write_json(step_dir / "verification.json", checks)
    report = [
        "# 第 7 步：最终数据集核验报告\n",
        f"生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}\n",
        f"核验对象：`data/final`（{fmt_int(len(manifest))} 张、{manifest['label'].nunique()} 类）。\n",
        "## 核验项\n",
        md_table(pd.DataFrame([
            ("记录数与 splits 表一致", "PASS" if counts_match else "FAIL"),
            ("标签与 label_map 一致", "PASS" if label_match else "FAIL"),
            ("路径全部存在", "PASS" if not bad_path else "FAIL"),
            ("全部可解码", "PASS" if not bad_decode else "FAIL"),
            ("全部 224×224", "PASS" if not bad_size else "FAIL"),
            ("全部 RGB", "PASS" if not bad_mode else "FAIL"),
            ("最终 MD5 无重复", "PASS" if dup_final == 0 else "FAIL"),
            ("原始 MD5 无重复", "PASS" if dup_orig == 0 else "FAIL"),
            ("group 不跨划分", "PASS" if group_leak == 0 else "FAIL"),
            ("原始 MD5 不跨划分", "PASS" if md5_leak == 0 else "FAIL"),
            ("三划分覆盖全部类别", "PASS" if all(not v for v in coverage.values()) else "FAIL"),
            ("无合成样本", "PASS" if synthetic == 0 else "FAIL"),
        ], columns=["检查项", "结论"])),
        "",
        f"## 总体结论：**{checks['总体结论']}**\n",
        f"- 划分数量：train {split_counts.get('train',0)} / val {split_counts.get('val',0)} / test {split_counts.get('test',0)}。\n",
        "- 校验和清单：`outputs/step7/checksums.sha256`（含清单表与每张图片的 SHA256）。\n",
        "- 复跑方式：`python -m src.step7_verify`；完整流水线：`python run_pipeline.py`。\n",
    ]
    (step_dir / "verification_report.md").write_text("\n".join(report), encoding="utf-8")

    print(f"核验结论：{checks['总体结论']}；{len(manifest)} 张，{manifest['label'].nunique()} 类")
    print(f"  输出：{step_dir}")
    if not passed:
        raise RuntimeError("最终数据集核验未通过，见 verification.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    try:
        main(args.config)
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
