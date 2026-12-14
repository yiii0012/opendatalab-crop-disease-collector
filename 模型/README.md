# 农作物种类与病害识别模型

基于 PlantDoc 小样数据集（1,045 张、25 个细分类别、12 种作物）的**多任务图像分类**项目。
一个共享的 MobileNetV3-Small 骨干网络同时输出三个结果：

| 任务 | 输出 | 类别数 |
|---|---|---|
| 作物种类 | Apple / Tomato / Corn … | 12 |
| 健康状态 | 健康 / 病害 | 2 |
| 具体病害 | Apple rust、Tomato late blight … | 25 |

数据集划分：train 750 / val 150 / test 145。图片已统一为 224×224。

## 目录结构

```
data/
├── manifest.csv            # 图片清单（crop / disease / healthy / image_path / split）
├── label_map.csv           # 25 类 label_id 映射
├── images/{train,val,test}/<类别文件夹>/*.jpg
└── crop_disease/
    ├── requirements.txt
    ├── outputs/            # 训练后生成：模型、曲线、评估报告、混淆矩阵
    └── src/
        ├── config.py       # 路径与超参数
        ├── dataset.py      # 数据读取、标签编码、增强、类别权重
        ├── model.py        # 多任务模型（MobileNetV3 + 3 个分类头）
        ├── train.py        # 训练入口（两阶段：冻结头部 → 整体微调）
        ├── evaluate.py     # 测试集评估 + 混淆矩阵
        └── predict.py      # 单图 / 文件夹推理（含中文结果）
```

## 环境准备

已自带虚拟环境 `crop_disease/.venv`（Python 3.12 + CPU 版 PyTorch）。
如需重建：

```powershell
cd C:\Users\Administrator\Desktop\data\crop_disease
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

有 NVIDIA 显卡时可改装 CUDA 版 PyTorch，训练会自动使用 GPU。

## 训练

```powershell
cd C:\Users\Administrator\Desktop\data\crop_disease
.\.venv\Scripts\python.exe src\train.py
```

常用参数：

```powershell
.\.venv\Scripts\python.exe src\train.py --epochs 20 --batch-size 16
.\.venv\Scripts\python.exe src\train.py --freeze-epochs 3 --finetune-lr 5e-5
```

训练流程：前 2 轮冻结 MobileNetV3 骨干、只训练三个任务头（lr=1e-3），
之后解冻整体微调（lr=1e-4，余弦退火）。按验证集三任务平均准确率保存
`outputs/best_model.pth`，并输出 `history.csv` 与 `training_curves.png`。

## 测试集评估

```powershell
.\.venv\Scripts\python.exe src\evaluate.py
```

生成 `outputs/test_metrics.txt`（每类 precision/recall/F1）和三张混淆矩阵图：
`confusion_crop.png`、`confusion_health.png`、`confusion_full.png`。

## 推理

```powershell
# 单张图片
.\.venv\Scripts\python.exe src\predict.py C:\path\to\leaf.jpg

# 整个文件夹（递归读取 jpg/png/bmp/webp）
.\.venv\Scripts\python.exe src\predict.py C:\path\to\images

# 输出候选 Top-3 与 JSON
.\.venv\Scripts\python.exe src\predict.py leaf.jpg --topk 3
.\.venv\Scripts\python.exe src\predict.py leaf.jpg --json
```

输出示例：

```
作物种类 : 番茄（Tomato，置信度 96.21%）
健康状态 : 病害（diseased，置信度 98.03%）
具体类别 : 番茄 晚疫病（Tomato late blight，置信度 93.40%）
```

## 实现说明与数据局限

1. **多任务学习**：总损失 = 25 类交叉熵 + 0.5×作物交叉熵 + 0.5×健康交叉熵；
   各任务按样本频次倒数加权，缓解番茄类样本偏多的不均衡问题。
2. **数据量小**：每类训练集仅约 30 张，因此采用 ImageNet 迁移学习 + 轻量骨干
   （MobileNetV3-Small）+ 数据增强（随机裁剪、翻转、旋转、颜色抖动）抑制过拟合。
3. **标签相关性偏差**：部分作物在小样中只出现健康叶片（如蓝莓、树莓、大豆），
   另一些只出现病害（如南瓜白粉病），健康头可能借助“作物种类”走捷径。
   评估报告中同时给出 25 类细粒度指标与两头一致率，解读时需注意这一点；
   扩充每类的健康/病害配对样本是提升泛化的关键。
4. `manifest.csv` 中的 `image_path` 前缀为 `data/final/images/`，代码会自动
   重映射到当前的 `images/` 目录，并按 `record_id` 兜底查找，无需手工改表。
5. 若数据集位置变化，可设置环境变量 `CROP_DATA_ROOT` 指向包含
   `manifest.csv` 与 `images/` 的目录。

## 传统机器学习对比实验（项目实践指南三）

除深度多任务模型外，`src/` 下还包含一套可复现的传统 ML 实验链，对应指南三的
模型比较、调参、数据方案、案例、改进、稳定性与最终测试：

```powershell
.\.venv\Scripts\python.exe src\ml_features.py     # 提取深度(576维)+HSV(96维)特征
.\.venv\Scripts\python.exe src\ml_experiments.py  # 跑完整实验，结果写入 outputs/ml/
.\.venv\Scripts\python.exe src\ml_predict.py 图片.jpg  # 用最终保存的 SVM 模型推理
```

`outputs/ml/` 产物：

- `step2_initial_compare.csv`：多数类基线 + 6 种模型在作物/健康/25 类任务上的对照
- `step3_svm_tuning.csv`：SVM 的 C/gamma 网格结果
- `step4_data_scheme.csv`：特征组合与每类样本量对照
- `step6_improvement.csv`：类别权重、软投票集成等改进对照
- `step7_stability.csv`：5 轮重抽验证集的稳定性结果
- `step8_test_metrics.csv`、`step8_test_predictions.csv`：预留测试集最终结果
- `final_ml_model.joblib`：入选模型（含标准化器、标签、超参数）
- `figs/`：对比、调参热力图、数据方案、改进、稳定性、测试混淆矩阵图
- `cases/`：报告使用的 3 个代表性案例图片

最终方案为 ImageNet 深度特征 + RBF-SVM（C=10, gamma=0.001），
测试集 accuracy=0.510、macro-F1=0.503。

## 在 PyCharm 中运行

1. `File → Open` 选择 `crop_disease` 目录。
2. `Settings → Project → Python Interpreter` 选择已有
   `crop_disease\.venv\Scripts\python.exe`。
3. 打开 `src/train.py`，右键 Run；运行 `evaluate.py`、`predict.py` 同理。
   给 `predict.py` 传图片路径：Run Configuration → Parameters 中填写图片路径。
