# 第 3 步：多源数据整合与核查报告

生成时间：2026-12-07 16:09

## 1. 整合口径

- **统一标签**：以 `src/labels.py` 为准，把文件夹名映射为“作物 + 病害/健康”的统一类别名。

- **PlantDoc**：保留官方 test 作为最终测试集；官方 train 按类别分层切 15% 作为验证集。

- **RiceLeaf**：无官方划分，按 `group_id`（原图 + 3 个几何变体）分组，按 70%/15%/15% 切 train/val/test，确保同一片叶子的变体不跨集。

- **去重**：沿用第 2 步结果，原始 MD5 与转码后 clean MD5 均要求全局唯一。


## 2. 整合结果

| 指标 | 数值 |
|---|---|
| 记录数 | 3,027 |
| 类别数 | 30 |
| 作物数 | 14 |
| train | 2,310 |
| val | 421 |
| test | 296 |

### 数据源 × 划分

| source | test | train | val |
|---|---|---|---|
| PlantDoc | 224 | 1,974 | 349 |
| RiceLeaf | 72 | 336 | 72 |

## 3. 核查结果

| 检查项 | 数量 | 结论 |
|---|---|---|
| 路径不存在 | 0 | PASS |
| 解码失败 | 0 | PASS |
| 宽高与清单不一致 | 0 | PASS |
| 原始 MD5 重复 | 0 | PASS |
| 转码后 MD5 重复 | 0 | PASS |
| 同组跨划分 | 0 | PASS |
| 同图跨划分 | 0 | PASS |

### 类别覆盖

| 划分 | 类别数 | 缺失类别 |
|---|---|---|
| train | 30 | 无 |
| val | 30 | 无 |
| test | 30 | 无 |

## 4. 整合后的类别分布

| 统一类别 | 作物 | test | train | val | total |
|---|---|---|---|---|---|
| Apple scab | Apple | 10 | 71 | 12 | 93 |
| Apple healthy | Apple | 9 | 70 | 12 | 91 |
| Apple rust | Apple | 10 | 67 | 12 | 89 |
| Bell pepper spot | Bell pepper | 9 | 53 | 9 | 71 |
| Bell pepper healthy | Bell pepper | 8 | 45 | 8 | 61 |
| Blueberry healthy | Blueberry | 10 | 90 | 16 | 116 |
| Cherry healthy | Cherry | 10 | 40 | 7 | 57 |
| Corn leaf blight | Corn | 10 | 152 | 27 | 189 |
| Corn rust | Corn | 10 | 90 | 16 | 116 |
| Corn gray leaf spot | Corn | 3 | 53 | 9 | 65 |
| Grape healthy | Grape | 12 | 48 | 9 | 69 |
| Grape black rot | Grape | 8 | 48 | 8 | 64 |
| Peach healthy | Peach | 9 | 88 | 15 | 112 |
| Potato early blight | Potato | 6 | 88 | 16 | 110 |
| Potato late blight | Potato | 5 | 81 | 14 | 100 |
| Raspberry healthy | Raspberry | 7 | 95 | 17 | 119 |
| Rice bacterial leaf blight | Rice | 24 | 112 | 24 | 160 |
| Rice brown spot | Rice | 24 | 112 | 24 | 160 |
| Rice leaf smut | Rice | 24 | 112 | 24 | 160 |
| Soybean healthy | Soybean | 8 | 48 | 9 | 65 |
| Squash powdery mildew | Squash | 6 | 105 | 19 | 130 |
| Strawberry healthy | Strawberry | 8 | 75 | 13 | 96 |
| Tomato Septoria leaf spot | Tomato | 10 | 117 | 21 | 148 |
| Tomato late blight | Tomato | 10 | 85 | 15 | 110 |
| Tomato bacterial spot | Tomato | 8 | 86 | 15 | 109 |
| Tomato mold | Tomato | 6 | 71 | 13 | 90 |
| Tomato early blight | Tomato | 9 | 65 | 12 | 86 |
| Tomato yellow leaf curl virus | Tomato | 5 | 59 | 10 | 74 |
| Tomato healthy | Tomato | 8 | 47 | 8 | 63 |
| Tomato mosaic virus | Tomato | 10 | 37 | 7 | 54 |

## 5. 结论与遗留问题

- 整合后 **3,027** 张、**30** 类，三个划分均覆盖全部类别。

- 未发现路径、解码、MD5 或分组泄漏问题，可以进入 EDA。

- 仍存在类别不平衡：最大类与最小类差距明显，需在第 5 步通过候选数据集比较处理。

- PlantDoc（田间、复杂背景）与 RiceLeaf（近景、背景较单一）存在域差异，后续评估应分源报告指标。
