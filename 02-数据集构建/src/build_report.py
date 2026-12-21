"""生成自包含 HTML 数据集报告（指南二 · 二、数据集报告要求 四部分）。"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import pandas as pd

from .common import PROJECT_ROOT, load_config, md_table, out_dir, resolve

CSS = """
body{font-family:'Microsoft YaHei',Segoe UI,sans-serif;margin:0;background:#f5f6f8;color:#222;}
.wrap{max-width:1000px;margin:0 auto;padding:32px 28px 64px;background:#fff;}
h1{font-size:26px;border-bottom:3px solid #2f6fb2;padding-bottom:10px;}
h2{font-size:20px;margin-top:36px;color:#2f6fb2;border-left:5px solid #2f6fb2;padding-left:10px;}
h3{font-size:16px;margin-top:22px;}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px;}
th,td{border:1px solid #d8dce2;padding:6px 8px;text-align:left;vertical-align:top;}
th{background:#eef3f9;}
tr:nth-child(even) td{background:#fafbfc;}
img{max-width:100%;border:1px solid #e973;margin:10px 0;}
code,pre{font-family:Consolas,monospace;background:#f2f4f7;border-radius:4px;}
pre{padding:10px;overflow-x:auto;font-size:12px;}
.note{background:#fff8e6;border-left:4px solid #e6a23c;padding:10px 12px;margin:12px 0;font-size:13px;}
.ok{color:#1a7f37;font-weight:600;}
.bad{color:#c0392b;font-weight:600;}
.meta{color:#666;font-size:13px;}
"""


def img_tag(path: Path, alt: str) -> str:
    if not path.exists():
        return f"<p class='meta'>[图缺失：{alt}]</p>"
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{alt}">'


def read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8-sig")


def html_table(df: pd.DataFrame) -> str:
    md = md_table(df)
    # 简单把 markdown 表转 html
    lines = [l for l in md.splitlines() if l.strip()]
    if len(lines) < 2:
        return "<p>（空表）</p>"
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    out = ["<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"]
    for line in lines[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    o1, o2, o3, o4, o5, o6, o7 = (out_dir(cfg, f"step{i}") for i in range(1, 8))
    final_root = resolve(cfg["paths"]["data"]) / "final"
    reports = resolve(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)

    src = read_csv(o1 / "summary_by_source.csv")
    checks1 = json.loads((o1 / "quality_checks.json").read_text(encoding="utf-8"))
    clean_sum = json.loads((o2 / "cleaning_summary.json").read_text(encoding="utf-8"))
    compare = read_csv(o2 / "class_counts_before_after.csv")
    removed = read_csv(o2 / "removed_records.csv")
    integ_checks = json.loads((o3 / "integration_checks.json").read_text(encoding="utf-8"))
    coverage = read_csv(o3 / "coverage_matrix.csv")
    eda = json.loads((o4 / "eda_answers.json").read_text(encoding="utf-8"))
    comp = read_csv(o5 / "comparison.csv")
    meta5 = json.loads((o5 / "candidate_meta.json").read_text(encoding="utf-8"))
    sel = read_csv(o6 / "selection.csv")
    sel_json = json.loads((o6 / "selection.json").read_text(encoding="utf-8"))
    ver = json.loads((o7 / "verification.json").read_text(encoding="utf-8"))
    final = read_csv(final_root / "manifest.csv")
    splits = read_csv(final_root / "splits.csv")
    label_map = read_csv(final_root / "label_map.csv")

    # 一条整合样本回溯
    raw = read_csv(o1 / "raw_manifest.csv")
    clean = read_csv(o2 / "clean_manifest.csv")
    sample = final[final["source"] == "PlantDoc"].iloc[0]
    raw_row = raw[raw["md5"] == sample["md5_orig"]].iloc[0]
    clean_row = clean[clean["md5"] == sample["md5_orig"]].iloc[0]
    trace = pd.DataFrame([
        {"阶段": "原始记录", "文件": raw_row["file_name"], "路径": raw_row["path"],
         "标签": raw_row["label_raw"], "划分": raw_row["source_split"], "MD5": raw_row["md5"]},
        {"阶段": "清洗后", "文件": clean_row["file_name"], "路径": clean_row["clean_path"],
         "标签": clean_row["label"], "划分": clean_row["source_split"], "MD5": clean_row["md5"]},
        {"阶段": "最终数据集", "文件": Path(sample["image_path"]).name, "路径": sample["image_path"],
         "标签": sample["label"], "划分": sample["split"], "MD5": sample["md5_orig"]},
    ])

    parts = []
    parts.append(f"<h1>{cfg['project_name']} · 数据集报告</h1>")
    parts.append(f"<p class='meta'>生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}　|　"
                 f"代码仓库：<a href='https://github.com/yiii0012/opendatalab-crop-disease-collector'>"
                 f"https://github.com/yiii0012/opendatalab-crop-disease-collector</a>　|　"
                 f"最终数据集：{sel_json['chosen']}（{sel_json['total']} 张 / {sel_json['classes']} 类）</p>")

    # ---- 1 数据质量与整合 ----
    parts.append("<h2>一、数据质量与整合</h2>")
    parts.append("<h3>1.1 数据源清单与用途</h3>")
    src_note = pd.DataFrame([
        {"数据源": "PlantDoc", "记录数": int(src.loc[src['数据源'] == 'PlantDoc', '图片数'].iloc[0]),
         "覆盖": "13 种作物、28 类（train/test 官方划分）", "关键字段": "文件夹类别名、图片",
         "用途": "主数据源，最终建模范围"},
        {"数据源": "RiceLeaf", "记录数": int(src.loc[src['数据源'] == 'RiceLeaf', '图片数'].iloc[0]),
         "覆盖": "水稻 3 类（无官方划分）", "关键字段": "文件夹类别名、原图分组",
         "用途": "多源整合与域差异对照源，不进入最终数据集"},
    ])
    parts.append(html_table(src_note))
    parts.append("<p>实际取得的数据能否满足任务：PlantDoc 覆盖开题所需的多种作物叶片病害单标签分类，"
                 "但存在重复、标签冲突、稀有类与分辨率差异，需清洗与筛选后方可建模；RiceLeaf 用于验证多源整合流程与域差异，"
                 "因任务范围以用户 PlantDoc 为准而不纳入最终集。</p>")
    parts.append("<h3>1.2 质量检查规则与结果</h3>")
    parts.append(html_table(pd.DataFrame([
        ("可读性", "PIL 解码 + 二次 verify", checks1["不可读图片数"], "剔除不可读"),
        ("精确重复", "原始 MD5 分组", checks1["重复文件组数"], "同标签留一、冲突整组删"),
        ("标签冲突", "同 MD5 多标签", checks1["标签冲突重复组数"], "整组删除"),
        ("跨划分重复", "同 MD5 跨 train/test", checks1["跨划分重复组数"], "整组删除"),
        ("格式一致", "扩展名 vs 真实格式", checks1["扩展名与真实格式不一致数"], "统一转码"),
        ("色彩模式", "mode != RGB", checks1["非RGB图片数"], "转 RGB"),
        ("小图", "短边 < 224", checks1["短边小于224的图片数"], "letterbox"),
    ], columns=["规则", "判定方法", "命中数", "处理"])))
    parts.append("<h3>1.3 处理前后变化</h3>")
    parts.append(html_table(pd.DataFrame([
        ("图片数", clean_sum["清洗前可读图片数"], clean_sum["清洗后图片数"]),
        ("类别数", clean_sum["清洗前类别数"], clean_sum["清洗后类别数"]),
        ("删除重复", "", clean_sum["删除重复文件数"]),
        ("删除冲突", "", clean_sum["删除标签冲突文件数"]),
        ("删除稀有类", "", clean_sum["删除稀有类图片数"]),
    ], columns=["指标", "处理前", "处理后/删除"])))
    parts.append(html_table(compare.head(12).rename(columns={"label": "类别", "crop": "作物",
                                                            "before": "清洗前", "after": "清洗后", "removed": "删除"})))
    parts.append("<h3>1.4 多源整合匹配规则与结果</h3>")
    parts.append("<p>匹配规则：以 <code>src/labels.py</code> 将文件夹名映射为统一类别（作物+病害/健康）；"
                 "PlantDoc 保留官方 test、train 分层切 15% val；RiceLeaf 按原图 group 切 70/15/15；"
                 "全局要求原始 MD5 与转码 MD5 唯一、group 不跨划分。</p>")
    parts.append(html_table(pd.DataFrame([
        ("整合记录数", integ_checks["记录数"]),
        ("类别数", integ_checks["类别数"]),
        ("train/val/test", f"{integ_checks['划分样本数'].get('train')}/"
                          f"{integ_checks['划分样本数'].get('val')}/{integ_checks['划分样本数'].get('test')}"),
        ("MD5 重复", integ_checks["原始md5重复数"]),
        ("group 跨划分", integ_checks["group跨划分组数"]),
    ], columns=["指标", "值"])))
    parts.append(img_tag(o3 / "figures" / "fig1_source_split.png", "整合后数据源划分构成"))
    parts.append("<h3>1.5 一条整合样本的原始记录回溯</h3>")
    parts.append(html_table(trace))

    # ---- 2 EDA ----
    parts.append("<h2>二、探索性数据分析</h2>")
    qs = [
        ("问题1 类别是否均衡？", f"训练集最大类 {eda['训练集最大类'][0]}（{eda['训练集最大类'][1]} 张）、"
                              f"最小类 {eda['训练集最小类'][0]}（{eda['训练集最小类'][1]} 张），不平衡比 {eda['训练集不平衡比']}:1。",
         o4 / "figures" / "fig1_class_split.png"),
        ("问题2 作物结构如何？", f"共 {eda['作物数']} 种作物；番茄类别最多，水稻来自另一源、分布最均衡。",
         o4 / "figures" / "fig2_crop_composition.png"),
        ("问题3 规格是否满足 224 输入？", f"短边<224 共 {eda['短边小于224']} 张（{eda['短边小于224占比']}%），"
                                    f"极端长宽比 {eda['极端长宽比']} 张 → 采用 letterbox。",
         o4 / "figures" / "fig3_resolution.png"),
        ("问题4 清晰度是否有问题？", f"拉普拉斯方差中位 {eda['清晰度中位']}，P10={eda['清晰度P10']}，"
                                f"低于 P10 共 {eda['清晰度低于P10张数']} 张。",
         o4 / "figures" / "fig4_blur_by_crop.png"),
        ("问题5 是否存在域差异？", f"PlantDoc 与 RiceLeaf 的 HSV 中心距离见下表，存在明显域差异。",
         o4 / "figures" / "fig5_color_domain.png"),
        ("问题6 是否有近重复泄漏？", f"dHash≤4 共 {eda['近重复']['图片对_距离<=4']} 对，跨划分 "
                                f"{eda['近重复']['跨划分近重复对_距离<=4']} 对；精确重复已清除。",
         o4 / "figures" / "fig6_near_duplicate.png"),
    ]
    for title, ans, fig in qs:
        parts.append(f"<h3>{title}</h3><p>{ans}</p>")
        parts.append(img_tag(fig, title))
    parts.append(html_table(pd.DataFrame(eda["颜色源均值"]).rename(
        columns={"source": "数据源", "h_mean": "H", "s_mean": "S", "v_mean": "V"})))
    parts.append("<h3>发现如何影响候选设计（至少两项）</h3>")
    parts.append("<p>① 类别不平衡 + 小样本类 → 候选 C3 删除总样本不足类别、C4/C5 做上限采样或增强；"
                 "② 分辨率差异大 + 极端长宽比 → 最终统一 letterbox 224 而非拉伸；"
                 "③ 域差异 → 候选与最终仅保留 PlantDoc，避免混入异源背景；"
                 "④ 近重复 → 划分按 group、核验 MD5 唯一。</p>")

    # ---- 3 候选比较 ----
    parts.append("<h2>三、候选方案比较</h2>")
    parts.append(html_table(comp))
    parts.append("<p>设计依据与覆盖变化：C1 保留全部原始问题作对照；C2 清洗；C3 删除总样本&lt;60 的类别（"
                 + "、".join(meta5["dropped_labels_c3"]) + "）；C4 训练上限 24；C5 训练增强到 40。"
                 "所有候选按小样抽样（train≤30/val≤6/test≤6）。</p>")
    parts.append("<h3>用于后续建模的数据集与理由</h3>")
    parts.append(html_table(sel))
    parts.append(f"<p>最终选择 <b>{sel_json['chosen']}</b>：通过质量、全真实、评估稳健三条规则，"
                 f"且在通过者中每类训练样本最多。保留 C4 回答“更小规模是否够用”、C5 回答“增强是否带来收益”，"
                 f"二者与最终集共用同一 val/test 口径，便于后续对照实验。</p>")
    parts.append(img_tag(o5 / "figures" / "fig_candidate_train_counts.png", "候选集训练分布"))

    # ---- 4 最终数据集 ----
    parts.append("<h2>四、最终数据集说明</h2>")
    parts.append(f"<p>入选 <b>{sel_json['chosen']}</b>，保存于 <code>data/final/</code>："
                 f"图片 <code>images/{{split}}/{{label_slug}}/{{record_id}}.jpg</code>（224×224 letterbox、RGB、JPEG q95），"
                 f"清单 <code>manifest.csv</code>、标签表 <code>label_map.csv</code>、划分表 <code>splits.csv</code>、"
                 f"说明 <code>dataset_card.md</code>。核验结论 <span class='ok'>{ver['总体结论']}</span>。</p>")
    parts.append("<h3>字段说明</h3>")
    parts.append(html_table(pd.DataFrame([
        ("record_id", "唯一 ID"), ("split", "train/val/test"), ("label/label_id", "类别名/整数标签"),
        ("label_raw", "原始文件夹名"), ("crop/disease/healthy", "作物/病害/是否健康"),
        ("image_path", "相对项目根路径"), ("source/source_split", "数据源/官方划分"),
        ("group_id", "分组防泄漏"), ("md5_orig/md5_final", "清洗前/最终哈希"),
        ("width/height/mode", "恒 224/224/RGB"), ("is_synthetic", "恒 False"),
    ], columns=["字段", "用途"])))
    parts.append("<h3>划分记录</h3>")
    parts.append(html_table(splits.rename(columns={"label": "类别"})))
    parts.append(f"<p>合计 {len(final)} 张：train {int((final['split']=='train').sum())} / "
                 f"val {int((final['split']=='val').sum())} / test {int((final['split']=='test').sum())}。</p>")
    parts.append("<h3>生成与读取</h3>")
    parts.append("<pre>python run_pipeline.py            # 完整 7 步\n"
                 "python -m src.step6_select        # 仅重建最终集\n"
                 "python -m src.step7_verify        # 核验</pre>")
    parts.append("<pre>import pandas as pd\nfrom PIL import Image\n"
                 "m = pd.read_csv('data/final/manifest.csv', encoding='utf-8-sig')\n"
                 "im = Image.open(m.iloc[0]['image_path'])</pre>")
    parts.append("<p class='meta'>校验和：outputs/step7/checksums.sha256；"
                 "代码与运行说明见仓库 README.md。</p>")

    html = ("<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'>"
            f"<title>{cfg['project_name']} 数据集报告</title><style>{CSS}</style></head>"
            f"<body><div class='wrap'>{''.join(parts)}</div></body></html>")
    out = reports / "dataset_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"报告已生成：{out}（{out.stat().st_size/1e6:.1f} MB）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    main(args.config)
