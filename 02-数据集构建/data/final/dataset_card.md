# 最终数据集说明

入选候选：**C3_核心类小样**；来源：用户提供的 PlantDoc（`C:\Users\Administrator\Downloads\PlantDoc-Dataset-master`）。

## 保存形式

- 图片：`data/final/images/{split}/{label_slug}/{record_id}.jpg`，统一 224×224 letterbox（等比缩放+白边）、RGB、JPEG q95。

- 清单：`data/final/manifest.csv`（UTF-8-SIG），一行一张图。

- 标签表：`data/final/label_map.csv`（label_id 与类别名映射）。

- 划分表：`data/final/splits.csv`（每类 train/val/test 数量）。

## 字段用途

| 字段 | 用途 |
|---|---|
| record_id | 唯一 ID，源自清洗阶段 MD5 前缀 |
| split | train / val / test |
| label / label_id | 统一类别名 / 整数标签（见 label_map） |
| label_raw | PlantDoc 原始文件夹名，便于回溯 |
| crop / disease / healthy | 作物 / 病害 / 是否健康，用于分层与分组评估 |
| image_path | 相对项目根的图片路径 |
| source / source_split | 数据源与官方划分（PlantDoc train/test） |
| group_id | 分组 ID，防止同图变体跨集 |
| md5_orig / md5_final | 清洗前 / 最终文件哈希，用于核验 |
| width / height / mode | 最终规格，应恒为 224/224/RGB |
| is_synthetic | 是否合成样本，本数据集恒为 False |

## 划分方式与数量

- test：PlantDoc 官方 test 的小样子集（每类≤6）。

- val：PlantDoc 官方 train 按类别分层切 15% 后再小样抽样（每类≤6）。

- train：其余官方 train 小样抽样（每类≤30）。

| 类别 | test | train | val | total |
|---|---|---|---|---|
| Apple healthy | 6 | 30 | 6 | 42 |
| Apple rust | 6 | 30 | 6 | 42 |
| Apple scab | 6 | 30 | 6 | 42 |
| Bell pepper healthy | 6 | 30 | 6 | 42 |
| Bell pepper spot | 6 | 30 | 6 | 42 |
| Blueberry healthy | 6 | 30 | 6 | 42 |
| Corn gray leaf spot | 3 | 30 | 6 | 39 |
| Corn leaf blight | 6 | 30 | 6 | 42 |
| Corn rust | 6 | 30 | 6 | 42 |
| Grape black rot | 6 | 30 | 6 | 42 |
| Grape healthy | 6 | 30 | 6 | 42 |
| Peach healthy | 6 | 30 | 6 | 42 |
| Potato early blight | 6 | 30 | 6 | 42 |
| Potato late blight | 5 | 30 | 6 | 41 |
| Raspberry healthy | 6 | 30 | 6 | 42 |
| Soybean healthy | 6 | 30 | 6 | 42 |
| Squash powdery mildew | 6 | 30 | 6 | 42 |
| Strawberry healthy | 6 | 30 | 6 | 42 |
| Tomato Septoria leaf spot | 6 | 30 | 6 | 42 |
| Tomato bacterial spot | 6 | 30 | 6 | 42 |
| Tomato early blight | 6 | 30 | 6 | 42 |
| Tomato healthy | 6 | 30 | 6 | 42 |
| Tomato late blight | 6 | 30 | 6 | 42 |
| Tomato mold | 6 | 30 | 6 | 42 |
| Tomato yellow leaf curl virus | 5 | 30 | 6 | 41 |

合计 **1,045** 张：train 750 / val 150 / test 145。

## 如何生成

```powershell
.\.venv\Scripts\python.exe -m src.step6_select
```

## 如何读取

```python
import pandas as pd
from PIL import Image
m = pd.read_csv('data/final/manifest.csv', encoding='utf-8-sig')
row = m.iloc[0]
im = Image.open(row['image_path'])  # 相对项目根
label = row['label']
```
