# 03 建模实验

本阶段用 PlantDoc 小样对比 MobileNetV3-Small 多任务模型、固定特征加 SVM，以及供桌面应用使用的改进版叶片模型。任务包括 12 类作物、健康／病害两类和 25 类细分类，细分类标签含健康叶片。

## 数据与环境

默认读取 [第二阶段的最终数据集](../02-数据集构建/data/final/)，训练、验证、测试分别为 750、150、145 张。可用 `CROP_DATA_ROOT` 覆盖基线模型的数据路径。运行以下命令前，先在仓库根目录建立并激活虚拟环境。

```powershell
Set-Location '.\03-建模实验'
python -m pip install -r requirements.txt
```

## MobileNetV3 多任务基线

```powershell
python src\train.py
python src\evaluate.py
python src\predict.py "C:\path\to\leaf.jpg" --topk 3
```

基线训练先冻结共享骨干，再解冻微调。默认按三个任务验证准确率的平均值保存最佳模型。仓库包含现有权重 `outputs/best_model.pth`，可以从评估或推理开始。 [原测试指标](outputs/test_metrics.txt)

## 传统模型对照

```powershell
python src\ml_features.py
python src\ml_experiments.py
python src\ml_predict.py "C:\path\to\leaf.jpg"
```

实验比较特征组合、每类样本量、六种分类器和多数类基线，并记录 SVM 调参、稳定性和最终测试结果。重新提取特征可以让案例图像路径指向本机数据集。 [SVM 最终结果](outputs/ml/step8_test_metrics.csv)

## 桌面版叶片模型

改进版从原 MobileNetV3 和 ResNet18 提取特征，在验证集选择模型，然后在同一 145 张测试图上评估。训练需要 `onnx`、`onnxruntime` 和固定的 [ResNet18 ImageNet 权重](https://download.pytorch.org/models/resnet18-5c106cde.pth)。

```powershell
python -m pip install onnx onnxruntime
python src\train_disease.py --data '..\02-数据集构建\data\final' --baseline 'outputs\best_model.pth' --resnet 'C:\path\to\resnet18-5c106cde.pth' --output 'outputs\disease.onnx'
```

| 测试任务 | MobileNetV3 基线 | 桌面版模型 |
|---|---:|---:|
| 作物识别 | 60.00% | 73.10% |
| 健康／病害 | 88.97% | 91.72% |
| 25 类细分类 | 46.90% | 51.72% |

[详细评估](outputs/disease_metrics.json)记录准确率、Macro-F1 和所选参数。应用使用的 ONNX 权重及标签位于 [软件交付目录](../04-软件交付/app/models/)。
