# 第 2 步：数据质量检查与清洗报告

生成时间：2026-12-07 16:08

## 1. 清洗前后总览

| 指标 | 清洗前 | 清洗后 |
|---|---|---|
| 图片数 | 3,058 | 3,027 |
| 类别数 | 31 | 30 |
| 作物数 | 14 | 14 |

## 2. 处理规则

1. **精确重复**：按原始文件 MD5 分组；同标签只保留一张（优先 PlantDoc train），其余删除。

2. **标签冲突**：同一张图对应多个标签时，整组删除，不做主观裁决，避免把噪声带入训练。

3. **稀有类别**：清洗后样本少于 20 张的类别整类删除；本数据集仅 `Tomato spider mites` 触发。

4. **统一转码**：EXIF 方向校正、透明底合成白底、CMYK/RGBA/L 全部转 RGB，保存为 JPEG（quality=95）。

5. **不做缩放**：本步保留原始分辨率，224×224 的建模版本在最终数据集阶段生成。


## 3. 删除明细

| 原因 | 删除张数 |
|---|---|
| 重复文件（含转码后） | 5 |
| 标签冲突（含转码后） | 24 |
| 类别样本过少 | 2 |

### 重复/冲突样例（前 30 条）

| source | label_raw | file_name | remove_reason | remove_detail |
|---|---|---|---|---|
| PlantDoc | Blueberry leaf | blueberry-leaves-normal-above-and-iron-deficient-below-bgahf8.jpg | 重复文件 | 同标签重复，保留 blueberry-leaves-normal-above-and-iron-deficient-below-bgahf8.jpg |
| PlantDoc | Corn Gray leaf spot | IMG_42231.jpg | 标签冲突 | 同一文件对应多个标签：Corn Gray leaf spot / Corn leaf blight |
| PlantDoc | Corn leaf blight | IMG_42231.jpg | 标签冲突 | 同一文件对应多个标签：Corn Gray leaf spot / Corn leaf blight |
| PlantDoc | Corn leaf blight | 2015070295153021.jpg | 标签冲突 | 同一文件对应多个标签：Corn Gray leaf spot / Corn leaf blight |
| PlantDoc | Corn Gray leaf spot | 2015070295153021.jpg | 标签冲突 | 同一文件对应多个标签：Corn Gray leaf spot / Corn leaf blight |
| PlantDoc | Corn leaf blight | corn-gray-leaf-spot-f4.jpg | 标签冲突 | 同一文件对应多个标签：Corn Gray leaf spot / Corn leaf blight |
| PlantDoc | Corn Gray leaf spot | corn-gray-leaf-spot-f4.jpg | 标签冲突 | 同一文件对应多个标签：Corn Gray leaf spot / Corn leaf blight |
| PlantDoc | Potato leaf early blight | backus-056-potato-blight.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |
| PlantDoc | Potato leaf late blight | backus-056-potato-blight.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |
| PlantDoc | Potato leaf late blight | 1421_0.jpeg_itok=FMtmgePj.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |
| PlantDoc | Potato leaf early blight | 1421_0.jpeg_itok=FMtmgePj.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |
| PlantDoc | Potato leaf late blight | 5816740026_d42ef24413_Phytophthora-Infestans.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |
| PlantDoc | Potato leaf early blight | 5816740026_d42ef24413_Phytophthora-Infestans.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |
| PlantDoc | Potato leaf late blight | irish-blight-symptoms-on-potato-leaves-atmf8b.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |
| PlantDoc | Potato leaf early blight | irish-blight-symptoms-on-potato-leaves-atmf8b.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |
| PlantDoc | Tomato leaf bacterial spot | tomato_V8.jpg | 标签冲突 | 同一文件对应多个标签：Tomato Septoria leaf spot / Tomato leaf bacterial spot |
| PlantDoc | Tomato Septoria leaf spot | tomato_V8.jpg | 标签冲突 | 同一文件对应多个标签：Tomato Septoria leaf spot / Tomato leaf bacterial spot |
| PlantDoc | Tomato leaf yellow virus | tylcv-seminar-1-638.jpg | 重复文件 | 同标签重复，保留 tylcv-seminar-1-638.jpg |
| PlantDoc | Tomato Septoria leaf spot | early-blight-septoria-ls-fig-3.jpg | 重复文件 | 同标签重复，保留 early-blight-septoria-ls-fig-3.jpg |
| PlantDoc | Potato leaf early blight | 18028_1.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |
| PlantDoc | Potato leaf late blight | 24064_1.jpg | 标签冲突 | 同一文件对应多个标签：Potato leaf early blight / Potato leaf late blight |

## 4. 清洗后类别分布（前 15 类）

| label | crop | before | after | removed |
|---|---|---|---|---|
| Corn leaf blight | Corn | 192 | 189 | 3 |
| Rice bacterial leaf blight | Rice | 160 | 160 | 0 |
| Rice brown spot | Rice | 160 | 160 | 0 |
| Rice leaf smut | Rice | 160 | 160 | 0 |
| Tomato Septoria leaf spot | Tomato | 151 | 148 | 3 |
| Squash powdery mildew | Squash | 130 | 130 | 0 |
| Raspberry healthy | Raspberry | 119 | 119 | 0 |
| Blueberry healthy | Blueberry | 117 | 116 | 1 |
| Corn rust | Corn | 116 | 116 | 0 |
| Peach healthy | Peach | 112 | 112 | 0 |
| Potato early blight | Potato | 117 | 110 | 7 |
| Tomato late blight | Tomato | 111 | 110 | 1 |
| Tomato bacterial spot | Tomato | 110 | 109 | 1 |
| Potato late blight | Potato | 105 | 100 | 5 |
| Strawberry healthy | Strawberry | 96 | 96 | 0 |

## 5. 结论

- 清洗后保留 **3,027** 张、**30** 类、**14** 种作物，全部为 RGB JPEG。

- 清洗后 `clean_md5` 无重复，说明精确重复已清除；近重复（裁剪/旋转/水印）留到 EDA 阶段评估。

- 水稻 480 张由 120 张原图各 3 个几何变体组成，`group_id` 已保留，下一步按组划分。
