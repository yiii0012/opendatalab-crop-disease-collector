# 第 7 步：最终数据集核验报告

生成时间：2026-12-07 16:35

核验对象：`data/final`（1,045 张、25 类）。

## 核验项

| 检查项 | 结论 |
|---|---|
| 记录数与 splits 表一致 | PASS |
| 标签与 label_map 一致 | PASS |
| 路径全部存在 | PASS |
| 全部可解码 | PASS |
| 全部 224×224 | PASS |
| 全部 RGB | PASS |
| 最终 MD5 无重复 | PASS |
| 原始 MD5 无重复 | PASS |
| group 不跨划分 | PASS |
| 原始 MD5 不跨划分 | PASS |
| 三划分覆盖全部类别 | PASS |
| 无合成样本 | PASS |

## 总体结论：**PASS**

- 划分数量：train 750 / val 150 / test 145。

- 校验和清单：`outputs/step7/checksums.sha256`（含清单表与每张图片的 SHA256）。

- 复跑方式：`python -m src.step7_verify`；完整流水线：`python run_pipeline.py`。
