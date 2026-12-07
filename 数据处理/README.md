# 农产品叶片病害识别 · 数据集构建流水线（指南二 · 一/二/三）

本仓库实现《机器学习实战项目指南（二）》"一、分步实施要求"的全部 7 步，并产出"二、数据集报告要求"的 HTML 报告。
最终建模数据集以用户提供的 **PlantDoc**（`C:\Users\Administrator\Downloads\PlantDoc-Dataset-master`）为准；
RiceLeaf 仅作为多源整合与域差异的对照源，不进入最终数据集。

## 目录结构

```
plantdoc_pipeline/
├─ run_pipeline.py            # 一键运行 7 步（可 --from-step / --to-step / --report）
├─ config.json                # 数据源路径、抽样上限、划分比例、最终尺寸
├─ requirements.txt
├─ README.md
├─ src/
│  ├─ common.py               # 公共工具（读写/哈希/letterbox/图表/表格）
│  ├─ labels.py               # 原始文件夹名 -> 统一类别/作物/病害 映射
│  ├─ step1_inventory.py      # 1 盘点原始数据
│  ├─ step2_clean.py          # 2 质量检查与清洗（去重/冲突/稀有类/转码）
│  ├─ step3_integrate.py      # 3 多源整合与核查（划分/防泄漏）
│  ├─ step4_eda.py            # 4 探索性数据分析（6 个问题）
│  ├─ step5_candidates.py     # 5 构建并比较 5 套候选（小样本）
│  ├─ step6_select.py         # 6 数据级规则选择 + 生成最终 224 数据集
│  ├─ step7_verify.py         # 7 保存核验 + SHA256 校验和
│  └─ build_report.py         # 生成自包含 HTML 数据集报告
├─ data/
│  ├─ clean/                  # 清洗后全分辨率图（中间产物）
│  ├─ augmented/              # C5 合成样本（中间产物）
│  └─ final/                  # ★ 最终数据集
│     ├─ images/{split}/{label_slug}/{record_id}.jpg
│     ├─ manifest.csv / label_map.csv / splits.csv / dataset_card.md
├─ outputs/step1..step7/      # 各步清单、汇总、检查 JSON、图表、报告
└─ reports/dataset_report.html  # ★ 提交用数据集报告（自包含）
```

## 环境

Windows + Python 3.10+（验证 3.12）。依赖见 `requirements.txt`。

```powershell
cd plantdoc_pipeline
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

## 运行

完整 7 步 + 报告：

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --report
```

只跑某几步 / 只重建最终集 / 只核验：

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --from-step 5 --to-step 7
.\.venv\Scripts\python.exe -m src.step6_select
.\.venv\Scripts\python.exe -m src.step7_verify
.\.venv\Scripts\python.exe -m src.build_report
```

换数据源或抽样规模：编辑 `config.json` 的 `sources[].root`、`small_*_cap`、`c4_train_cap`、`c5_train_target`、`final_size`。
新增类别需在 `src/labels.py` 的 `LABEL_MAP` 登记，否则第 1 步会报错提示。

## 读取最终数据集

```python
import pandas as pd
from PIL import Image
m = pd.read_csv("data/final/manifest.csv", encoding="utf-8-sig")
row = m.iloc[0]
im = Image.open(row["image_path"])   # 相对项目根；224x224 RGB
label, split = row["label"], row["split"]
```

## 本次结果摘要

- 盘点：PlantDoc 2,578 + RiceLeaf 480 = 3,058 张；重复 12 组、冲突 9 组、跨划分 11 组。
- 清洗：3,058 → 3,027 张（删重复 5、冲突 24、稀有类 2），统一 RGB JPEG。
- 整合：3,027 张、30 类；train 2,310 / val 421 / test 296；MD5 与 group 均无跨集。
- 候选（小样）：C1 1,134 / C2 1,129 / C3 1,045 / C4 895 / C5 1,295 张。
- 最终：**C3_核心类小样**，1,045 张、25 类，train 750 / val 150 / test 145，224×224 letterbox，核验 PASS。

## 提交

- 代码仓库：https://github.com/yiii0012/opendatalab-crop-disease-collector （代码 + 本 README 上传至此）。
- 报告：`reports/dataset_report.html`（自包含，含四部分与图表），抬头已附仓库链接。
