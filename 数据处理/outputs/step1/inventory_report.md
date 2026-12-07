# 第 1 步：原始数据盘点报告

项目：农产品叶片病害识别数据集构建  
生成时间：2026-12-07 15:59

## 1. 数据源清单

| 数据源 | 类型 | 根目录 | 说明 |
|---|---|---|---|
| PlantDoc | split_folder | C:\Users\Administrator\Downloads\PlantDoc-Dataset-master\PlantDoc-Dataset-master | 田间拍摄，13 种作物，官方 train/test 划分 |
| RiceLeaf | class_folder | C:\Users\Administrator\Downloads\3-class-riceleafdisease | 水稻 3 类，每类 40 张原图 + 3 个几何变体，按原图分组划分 |

## 2. 记录数量与覆盖范围

本次共扫描 **3,058** 张图片，其中可读 **3,058** 张、不可读 **0** 张；覆盖 **31** 个类别、**14** 种作物。

| 数据源 | 图片数 | 可读 | 类别数 | 作物数 | 大小MB |
|---|---|---|---|---|---|
| PlantDoc | 2,578 | 2,578 | 28 | 13 | 950.20 |
| RiceLeaf | 480 | 480 | 3 | 1 | 79.50 |

## 3. 关键字段说明

| 字段 | 含义 | 示例/说明 |
|---|---|---|
| source | 数据源名称 | PlantDoc / RiceLeaf |
| source_split | 数据源自带划分 | PlantDoc: train/test；RiceLeaf: 空 |
| label_raw | 原始文件夹类别名 | 保留原值，便于回溯 |
| label | 统一类别名 | 跨源合并时使用 |
| crop | 作物 | 从类别名解析 |
| disease | 病害名 | healthy 表示健康 |
| group_id | 分组 ID | 水稻按原图分组，防止几何变体跨集 |
| md5 | 文件内容哈希 | 精确重复判定 |
| width/height/mode/format | 图像规格 | 解码后真实值 |
| min_side/aspect_ratio | 短边/长宽比 | 筛选小图与极端比例 |

## 4. 类别覆盖与分布

| 数据源 | 原始类别 | 统一类别 | 作物 | train | test | 未划分 | 合计 |
|---|---|---|---|---|---|---|---|
| PlantDoc | Apple Scab Leaf | Apple scab | Apple | 83 | 10 | 0 | 93 |
| PlantDoc | Apple leaf | Apple healthy | Apple | 82 | 9 | 0 | 91 |
| PlantDoc | Apple rust leaf | Apple rust | Apple | 79 | 10 | 0 | 89 |
| PlantDoc | Bell_pepper leaf spot | Bell pepper spot | Bell pepper | 62 | 9 | 0 | 71 |
| PlantDoc | Bell_pepper leaf | Bell pepper healthy | Bell pepper | 53 | 8 | 0 | 61 |
| PlantDoc | Blueberry leaf | Blueberry healthy | Blueberry | 106 | 11 | 0 | 117 |
| PlantDoc | Cherry leaf | Cherry healthy | Cherry | 47 | 10 | 0 | 57 |
| PlantDoc | Corn leaf blight | Corn leaf blight | Corn | 180 | 12 | 0 | 192 |
| PlantDoc | Corn rust leaf | Corn rust | Corn | 106 | 10 | 0 | 116 |
| PlantDoc | Corn Gray leaf spot | Corn gray leaf spot | Corn | 64 | 4 | 0 | 68 |
| PlantDoc | grape leaf | Grape healthy | Grape | 57 | 12 | 0 | 69 |
| PlantDoc | grape leaf black rot | Grape black rot | Grape | 56 | 8 | 0 | 64 |
| PlantDoc | Peach leaf | Peach healthy | Peach | 103 | 9 | 0 | 112 |
| PlantDoc | Potato leaf early blight | Potato early blight | Potato | 109 | 8 | 0 | 117 |
| PlantDoc | Potato leaf late blight | Potato late blight | Potato | 97 | 8 | 0 | 105 |
| PlantDoc | Raspberry leaf | Raspberry healthy | Raspberry | 112 | 7 | 0 | 119 |
| RiceLeaf | Bacterial leaf blight | Rice bacterial leaf blight | Rice | 0 | 0 | 160 | 160 |
| RiceLeaf | Brown spot | Rice brown spot | Rice | 0 | 0 | 160 | 160 |
| RiceLeaf | Leaf smut | Rice leaf smut | Rice | 0 | 0 | 160 | 160 |
| PlantDoc | Soyabean leaf | Soybean healthy | Soybean | 57 | 8 | 0 | 65 |
| PlantDoc | Squash Powdery mildew leaf | Squash powdery mildew | Squash | 124 | 6 | 0 | 130 |
| PlantDoc | Strawberry leaf | Strawberry healthy | Strawberry | 88 | 8 | 0 | 96 |
| PlantDoc | Tomato Septoria leaf spot | Tomato Septoria leaf spot | Tomato | 140 | 11 | 0 | 151 |
| PlantDoc | Tomato leaf late blight | Tomato late blight | Tomato | 101 | 10 | 0 | 111 |
| PlantDoc | Tomato leaf bacterial spot | Tomato bacterial spot | Tomato | 101 | 9 | 0 | 110 |
| PlantDoc | Tomato mold leaf | Tomato mold | Tomato | 85 | 6 | 0 | 91 |
| PlantDoc | Tomato Early blight leaf | Tomato early blight | Tomato | 79 | 9 | 0 | 88 |
| PlantDoc | Tomato leaf yellow virus | Tomato yellow leaf curl virus | Tomato | 70 | 6 | 0 | 76 |
| PlantDoc | Tomato leaf | Tomato healthy | Tomato | 55 | 8 | 0 | 63 |
| PlantDoc | Tomato leaf mosaic virus | Tomato mosaic virus | Tomato | 44 | 10 | 0 | 54 |
| PlantDoc | Tomato two spotted spider mites leaf | Tomato spider mites | Tomato | 2 | 0 | 0 | 2 |

## 5. 质量检查结果

| 检查项 | 数量 | 处理建议 |
|---|---|---|
| 不可读图片 | 0 | 需剔除或重新下载 |
| 重复文件组 | 12 | 涉及 24 张 |
| 标签冲突重复组 | 9 | 同图不同标签，直接删除 |
| 跨划分重复组 | 11 | 会造成测试泄漏 |
| 扩展名与真实格式不一致 | 6 | 统一转码即可 |
| 非 RGB 图片 | 11 | CMYK/RGBA/L 等，转 RGB |
| 短边 <224 | 187 | 上采样或 letterbox |
| 极端长宽比 | 412 | 注意 letterbox 留白 |

### 重复图片明细

| md5 | 数量 | 标签 | 划分 | 数据源 | 文件名 |
|---|---|---|---|---|---|
| 1fc7b6d3ecba2fe90bbf8f6078fd7e45 | 2 | Tomato Septoria leaf spot / Tomato leaf bacterial spot | test / train | PlantDoc | tomato_V8.jpg \| tomato_V8.jpg |
| 3311a7162f523ef7dc4f5b02033d6ecf | 2 | Tomato Septoria leaf spot | test / train | PlantDoc | early-blight-septoria-ls-fig-3.jpg \| early-blight-septoria-ls-fig-3.jpg |
| 33eb423bdbbc3a6ce8941be10a278a72 | 2 | Potato leaf early blight / Potato leaf late blight | train | PlantDoc | 18028_1.jpg \| 24064_1.jpg |
| 43ba8a87d9053032195c7c59bc01f1fc | 2 | Corn Gray leaf spot / Corn leaf blight | test / train | PlantDoc | IMG_42231.jpg \| IMG_42231.jpg |
| 5b4163adb2bd89b453328e8063b16f37 | 2 | Tomato leaf yellow virus | test / train | PlantDoc | tylcv-seminar-1-638.jpg \| tylcv-seminar-1-638.jpg |
| 8edd2518767e8b140ffe3c6f3d37609d | 2 | Corn Gray leaf spot / Corn leaf blight | test / train | PlantDoc | 2015070295153021.jpg \| 2015070295153021.jpg |
| a5c506de47aa579eb224f2c2c398fb7f | 2 | Corn Gray leaf spot / Corn leaf blight | test / train | PlantDoc | corn-gray-leaf-spot-f4.jpg \| corn-gray-leaf-spot-f4.jpg |
| ba5dcc6822fe97d13578703e2988b2ce | 2 | Blueberry leaf | test / train | PlantDoc | blueberry-leaves-normal-above-and-iron-deficient-below-bgahf8.jpg \| blueberry-leaves-normal-above-and-iron-deficient-below-bgahf8.jpg |
| bd890a743a88bd8a8a3046bc74a3eda3 | 2 | Potato leaf early blight / Potato leaf late blight | test / train | PlantDoc | irish-blight-symptoms-on-potato-leaves-atmf8b.jpg \| irish-blight-symptoms-on-potato-leaves-atmf8b.jpg |
| ce0ad99cdbbf5dedccd96061c88a6d99 | 2 | Potato leaf early blight / Potato leaf late blight | test / train | PlantDoc | backus-056-potato-blight.jpg \| backus-056-potato-blight.jpg |
| e4aff68ead58ba22a411c93db3a630af | 2 | Potato leaf early blight / Potato leaf late blight | test / train | PlantDoc | 5816740026_d42ef24413_Phytophthora-Infestans.jpg \| 5816740026_d42ef24413_Phytophthora-Infestans.jpg |
| f163947415e9d4e42bdc23720bec8a49 | 2 | Potato leaf early blight / Potato leaf late blight | test / train | PlantDoc | 1421_0.jpeg_itok=FMtmgePj.jpg \| 1421_0.jpeg_itok=FMtmgePj.jpg |

### 稀有类别

以下类别样本少于清洗阈值 20 张：Tomato spider mites（2 张）。

## 6. 对照任务的可用性核对

- 输入：叶片 RGB 图片，单标签分类；PlantDoc 为田间图，RiceLeaf 为室内/近景图，存在域差异。

- 评价依据：类别标签来自文件夹名；已发现同图不同标签，说明标签噪声真实存在，需在清洗阶段处理。

- 划分：PlantDoc 自带 train/test；RiceLeaf 无官方划分，需按原图分组切分，避免几何变体泄漏。

- 结论：数据可用，但必须先做去重、冲突标签剔除、稀有类处理和统一转码，才能进入建模。

## 7. 需要补充或调整的内容

1. 精确重复 12 组需去重；其中 9 组标签冲突，不能靠“保留一张”解决，应整组删除。

2. `Tomato spider mites` 仅 2 张，无法训练，清洗阶段删除。

3. 短边 <224 的图片占比不低，最终建模统一 letterbox 到 224×224。

4. RiceLeaf 每类 160 张由 40 张原图 + 3 个几何变体组成，必须按原图分组划分。

5. 后续若要扩充作物覆盖，可按同一目录规范追加数据源，并在 `src/labels.py` 登记标签。
