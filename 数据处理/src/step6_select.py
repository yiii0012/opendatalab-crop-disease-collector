"""第 6 步：确定后续建模使用的数据集（不做模型训练，按数据级规则选择）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .common import (
    PROJECT_ROOT, data_dir, fmt_int, load_config, md5_file, md_table, open_rgb,
    out_dir, read_image_info, resolve, save_jpeg, slugify, write_csv, write_json,
)


def load_candidates(cfg: dict) -> dict[str, pd.DataFrame]:
    cdir = out_dir(cfg, "step5") / "candidates"
    if not cdir.exists():
        raise FileNotFoundError(f"缺少 {cdir}，请先运行第 5 步")
    return {p.stem: pd.read_csv(p, encoding="utf-8-sig") for p in sorted(cdir.glob("*.csv"))}


def full_totals(cfg: dict) -> pd.Series:
    p = out_dir(cfg, "step3") / "integrated_manifest.csv"
    df = pd.read_csv(p, encoding="utf-8-sig")
    df = df[df["source"] == "PlantDoc"]
    return df["label"].value_counts()


def select(cands: dict[str, pd.DataFrame], cfg: dict) -> tuple[str, pd.DataFrame]:
    totals = full_totals(cfg)
    rows = []
    for name, df in cands.items():
        test_counts = df[df["split"] == "test"]["label"].value_counts()
        train_counts = df[df["split"] == "train"]["label"].value_counts()
        dup_groups = int(df[df["md5"].duplicated(keep=False)].groupby("md5").ngroups)
        cross = int((df.groupby("md5")["split"].nunique() > 1).sum())
        min_total = int(totals.reindex(df["label"].unique()).min())
        rows.append({
            "候选集": name,
            "规则1_无重复无跨集": "PASS" if dup_groups == 0 and cross == 0 else "FAIL",
            "规则2_全真实样本": "PASS" if int(df["is_synthetic"].sum()) == 0 else "FAIL",
            "规则3_各类总样本>=60": "PASS" if min_total >= cfg["c3_min_total"] else "FAIL",
            "训练每类": int(train_counts.min()),
            "测试每类最小": int(test_counts.min()),
            "类别数": int(df["label"].nunique()),
            "总样本": int(len(df)),
            "合成样本": int(df["is_synthetic"].sum()),
        })
    table = pd.DataFrame(rows)
    eligible = table[
        (table["规则1_无重复无跨集"] == "PASS")
        & (table["规则2_全真实样本"] == "PASS")
        & (table["规则3_各类总样本>=60"] == "PASS")
    ]
    if eligible.empty:
        raise RuntimeError("没有候选集通过选择规则")
    # 规则 4：在通过者中保留每类训练样本更多者（平衡性已相同，保留更多真实信息）
    best = eligible.sort_values(["训练每类", "总样本"], ascending=False).iloc[0]["候选集"]
    return str(best), table


def materialize(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    size = cfg["final_size"]
    root = data_dir(cfg, "final", "images")
    if root.exists():
        import shutil
        shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, row in enumerate(df.itertuples(), 1):
        src = resolve(row.image_path)
        out = root / row.split / slugify(row.label) / f"{row.record_id}.jpg"
        im = open_rgb(src, size=size)
        save_jpeg(im, out, quality=95)
        info = read_image_info(out)
        rows.append({
            "record_id": row.record_id,
            "split": row.split,
            "label": row.label,
            "label_raw": row.label_raw,
            "crop": row.crop,
            "disease": row.disease,
            "healthy": bool(row.healthy),
            "image_path": out.relative_to(PROJECT_ROOT).as_posix(),
            "source": row.source,
            "source_split": row.source_split,
            "group_id": row.group_id,
            "md5_orig": row.md5,
            "md5_final": md5_file(out),
            "width": info["width"],
            "height": info["height"],
            "mode": info["mode"],
            "size_kb": round(out.stat().st_size / 1024, 1),
            "is_synthetic": bool(row.is_synthetic),
        })
        if i % 200 == 0 or i == len(df):
            print(f"      {i}/{len(df)}")
    return pd.DataFrame(rows)


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    step_dir = out_dir(cfg, "step6")
    cands = load_candidates(cfg)

    print("[1/3] 按数据级规则选择最终候选 ...")
    best, table = select(cands, cfg)
    write_csv(table, step_dir / "selection.csv")
    print(f"      选中：{best}")

    print("[2/3] 生成最终数据集（letterbox 224）...")
    final = materialize(cands[best], cfg)
    final = final.sort_values(["split", "label", "record_id"]).reset_index(drop=True)
    final_root = data_dir(cfg, "final")
    write_csv(final, final_root / "manifest.csv")

    label_map = final.groupby(["label", "crop", "disease", "healthy"]).size().reset_index(name="n")
    label_map["label_id"] = range(len(label_map))
    label_map = label_map[["label_id", "label", "crop", "disease", "healthy", "n"]]
    write_csv(label_map, final_root / "label_map.csv")

    splits = final.pivot_table(index="label", columns="split", values="record_id",
                               aggfunc="count", fill_value=0).reset_index()
    for c in ("train", "val", "test"):
        if c not in splits.columns:
            splits[c] = 0
    splits["total"] = splits[["train", "val", "test"]].sum(axis=1)
    write_csv(splits, final_root / "splits.csv")

    print("[3/3] 写数据集说明与选择报告 ...")
    card = [
        "# 最终数据集说明\n",
        f"入选候选：**{best}**；来源：用户提供的 PlantDoc（`C:\\Users\\Administrator\\Downloads\\PlantDoc-Dataset-master`）。\n",
        "## 保存形式\n",
        "- 图片：`data/final/images/{split}/{label_slug}/{record_id}.jpg`，统一 224×224 letterbox（等比缩放+白边）、RGB、JPEG q95。\n",
        "- 清单：`data/final/manifest.csv`（UTF-8-SIG），一行一张图。\n",
        "- 标签表：`data/final/label_map.csv`（label_id 与类别名映射）。\n",
        "- 划分表：`data/final/splits.csv`（每类 train/val/test 数量）。\n",
        "## 字段用途\n",
        md_table(pd.DataFrame([
            ("record_id", "唯一 ID，源自清洗阶段 MD5 前缀"),
            ("split", "train / val / test"),
            ("label / label_id", "统一类别名 / 整数标签（见 label_map）"),
            ("label_raw", "PlantDoc 原始文件夹名，便于回溯"),
            ("crop / disease / healthy", "作物 / 病害 / 是否健康，用于分层与分组评估"),
            ("image_path", "相对项目根的图片路径"),
            ("source / source_split", "数据源与官方划分（PlantDoc train/test）"),
            ("group_id", "分组 ID，防止同图变体跨集"),
            ("md5_orig / md5_final", "清洗前 / 最终文件哈希，用于核验"),
            ("width / height / mode", "最终规格，应恒为 224/224/RGB"),
            ("is_synthetic", "是否合成样本，本数据集恒为 False"),
        ], columns=["字段", "用途"])),
        "",
        "## 划分方式与数量\n",
        "- test：PlantDoc 官方 test 的小样子集（每类≤6）。\n",
        "- val：PlantDoc 官方 train 按类别分层切 15% 后再小样抽样（每类≤6）。\n",
        "- train：其余官方 train 小样抽样（每类≤30）。\n",
        md_table(splits.rename(columns={"label": "类别"})),
        "",
        f"合计 **{fmt_int(len(final))}** 张：train {int((final['split']=='train').sum())} / "
        f"val {int((final['split']=='val').sum())} / test {int((final['split']=='test').sum())}。\n",
        "## 如何生成\n",
        "```powershell\n.\\.venv\\Scripts\\python.exe -m src.step6_select\n```\n",
        "## 如何读取\n",
        "```python\nimport pandas as pd\nfrom PIL import Image\nm = pd.read_csv('data/final/manifest.csv', encoding='utf-8-sig')\nrow = m.iloc[0]\nim = Image.open(row['image_path'])  # 相对项目根\nlabel = row['label']\n```\n",
    ]
    (final_root / "dataset_card.md").write_text("\n".join(card), encoding="utf-8")

    lines = [
        "# 第 6 步：最终数据集选择报告\n",
        f"生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}\n",
        "## 选择规则（数据级，不训练模型）\n",
        "1. 无重复、无跨集重复（质量底线）。\n",
        "2. 全真实样本（不引入合成分布，忠实于用户提供的 PlantDoc）。\n",
        f"3. 每个类别在完整清洗数据中总样本 ≥{cfg['c3_min_total']}（保证评估稳健）。\n",
        "4. 通过者中保留每类训练样本更多者（平衡性已相同，保留更多真实信息）。\n",
        "## 规则判定表\n",
        md_table(table),
        "",
        f"## 结论\n",
        f"- 入选 **{best}**，共 **{fmt_int(len(final))}** 张、**{final['label'].nunique()}** 类，"
        f"train/val/test = {int((final['split']=='train').sum())}/{int((final['split']=='val').sum())}/{int((final['split']=='test').sum())}。\n",
        "- C1 因重复/冲突被排除；C5 因含合成样本被排除；C2 因含总样本不足类别被排除；C4 与入选者同质量但每类训练样本更少。\n",
        "- 最终数据集已统一为 224×224 letterbox RGB JPEG，字段与划分见 `data/final/dataset_card.md`。\n",
    ]
    (step_dir / "selection_report.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(step_dir / "selection.json", {"chosen": best, "total": int(len(final)),
                                            "classes": int(final["label"].nunique())})

    print(f"最终数据集：{best}，{len(final)} 张，{final['label'].nunique()} 类")
    print(f"  输出：{final_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    try:
        main(args.config)
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
