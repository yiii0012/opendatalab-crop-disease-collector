# 国内数据源采集器：OpenDataLab

通过 **OpenDataLab（上海人工智能实验室）** 的 Python SDK 下载农作物病害数据集。国内网络可直接访问，不需要 VPN，也不需要 GitHub。

当前支持：

| 数据集 | 规模 | 许可 | 页面 |
|---|---|---|---|
| PlantDoc | 2,598 张，13 种作物，17 类病害 | CC BY 4.0 | https://opendatalab.com/OpenDataLab/PlantDoc |
| PlantVillage | 61,486 张，39 类（含背景） | CC0 1.0 | https://opendatalab.com/OpenDataLab/PlantVillage |

## 环境依赖

Python 3.9 及以上：

```bash
pip install -r requirements.txt
```

依赖：

- `openxlab`：OpenDataLab 官方 SDK
- `Pillow`：图片打开、转 RGB、缩放
- `tqdm`：进度条

## 注册与 AK/SK

1. 打开 https://opendatalab.com/ 注册/登录。
2. 进入 **个人中心 → 账号与安全 → 密钥管理**，获取 **Access Key（AK）** 和 **Secret Key（SK）**；如果为空，点“添加密钥”。
3. 项目根目录提供 `.env.example`，复制为 `.env` 后填入 AK/SK，代码会自动读取：

```ini
OPENXLAB_AK=你的AK
OPENXLAB_SK=你的SK
```

也可以设置环境变量：

Windows PowerShell：

```powershell
$env:OPENXLAB_AK="你的AK"
$env:OPENXLAB_SK="你的SK"
```

Linux / macOS：

```bash
export OPENXLAB_AK="你的AK"
export OPENXLAB_SK="你的SK"
```

`.env` 已加入 `.gitignore`，不要把 AK/SK 写进 `.py` 或提交到 Git；如果泄露，在个人中心删除并重新生成。

## 运行

只查看数据集信息：

```bash
python collect_opendatalab.py --dataset plantdoc --info
```

下载并整理 PlantDoc：

```bash
python collect_opendatalab.py --dataset plantdoc
```

下载 PlantVillage：

```bash
python collect_opendatalab.py --dataset plantvillage
```

两个都下载：

```bash
python collect_opendatalab.py --dataset all
```

只下载、不整理：

```bash
python collect_opendatalab.py --dataset plantdoc --no-organize
```

## 输出

```
data/
├── raw/<dataset>/            # OpenDataLab 原始下载内容
├── organized/<class_id>/     # 按类别整理后的 JPEG
├── metadata/metadata.csv     # 数据集、划分、类别、尺寸、许可、路径
└── logs/collect.log
```

`metadata.csv` 字段：

`dataset, split, class_id, class_name, source_path, file_path, width, height, license, source_url, sha256`

## 代码做了什么

1. 调用 `openxlab.dataset.get()` 下载整个数据集仓库；
2. 自动解压 zip / tar / tar.gz；
3. 扫描 `train/test/class` 等常见目录结构，识别类别和划分；
4. 统一转成 RGB JPEG，长边缩放到 1600，过滤过小图片；
5. 按 SHA-256 去重；
6. 输出整理后的目录和 `metadata.csv`。

## 与开题报告的关系

OpenDataLab 是**国内数据集平台 + Python SDK**，可以作为报告中的国内补充数据源。需要注意：指南要求“主要数据须自行编写程序从公开 API 或允许采集的网页获取，现成下载的数据集只可作为补充”。因此建议：

- 主数据：自采田间图像 + Wikimedia/Flickr/Bing 等 API 采集；
- 补充数据：OpenDataLab 的 PlantDoc / PlantVillage；
- 这样既满足“至少三个数据源”，也满足“现成数据集只作补充”的要求。

如果只需要一个国内、稳定、能写代码下载的数据源，OpenDataLab 是目前比较合适的选择。国家农业科学数据中心（https://www.agridata.cn/）也有柑橘黄龙病、水稻病虫害等数据，但以网页申请/下载为主，没有稳定的公开 API，暂不建议用代码自动采集。

## 常见问题

**Q：提示未配置 AK/SK？**  
A：在 OpenDataLab 用户中心获取 AK/SK，并设置 `OPENXLAB_AK`、`OPENXLAB_SK`。

**Q：下载很慢？**  
A：PlantDoc 约 1.8 GB，PlantVillage 更大；建议先用 `--dataset plantdoc` 测试。

**Q：下载后没找到图片？**  
A：不同数据集压缩结构不同，程序会先解压再扫描；如果仍为空，检查 `data/raw/<dataset>/` 目录，或手动解压后重新运行。

**Q：类别名是中文/空格？**  
A：程序会转成小写、下划线分隔的 `class_id`，原始类别名保留在 `class_name` 字段。

**Q：能直接用于 PyTorch 吗？**  
A：可以，`data/organized/<class_id>/` 就是 `ImageFolder` 需要的目录结构；`metadata.csv` 可用于自定义划分。
