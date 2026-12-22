# 01 选题与采集

本项目面向田间巡查与农业教学，使用照片初筛叶片病害和可见害虫。本阶段提供通过 OpenDataLab Python SDK 下载、解压和整理图像的脚本。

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

## 实际采用的数据

本仓库的最终建模小样来自 PlantDoc。PlantVillage 是采集器可以下载的数据集，RiceLeaf 在第二阶段用于数据差异对照。最终数据集构建和样本数量见 [02-数据集构建](../02-数据集构建/README.md)。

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
