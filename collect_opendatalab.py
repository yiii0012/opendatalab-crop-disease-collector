#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
国内数据源采集器：OpenDataLab（上海人工智能实验室）

功能：
1. 通过 OpenDataLab Python SDK 下载公开农作物病害数据集，不需要 VPN；
2. 支持 PlantDoc（2,598 张，13 种作物，17 类病害）和 PlantVillage；
3. 自动解压 zip / tar / tar.gz；
4. 按“类别/图片”整理成训练可用的目录；
5. 生成 metadata.csv，记录来源、类别、划分、尺寸、路径和许可。

用法：
    # 方式一（推荐）：在项目根目录新建 .env，写入：
    # OPENXLAB_AK=你的AK
    # OPENXLAB_SK=你的SK
    # 方式二：设置环境变量 OPENXLAB_AK / OPENXLAB_SK
    python collect_opendatalab.py --dataset plantdoc
    python collect_opendatalab.py --dataset plantvillage
    python collect_opendatalab.py --dataset all
"""

import argparse
import csv
import hashlib
import io
import logging
import os
import re
import shutil
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageFile, ImageOps
from tqdm import tqdm

try:
    RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:  # Pillow < 9.1
    RESAMPLE = Image.LANCZOS

ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_dotenv(path=None):
    """读取项目根目录或当前工作目录下的 .env，不覆盖已有环境变量。"""
    candidates = []
    if path:
        candidates.append(Path(path))
    candidates.append(Path(__file__).resolve().parent / ".env")
    candidates.append(Path.cwd() / ".env")

    for env_path in candidates:
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)
        return


load_dotenv()

DATASETS = {
    "plantdoc": {
        "repo": "OpenDataLab/PlantDoc",
        "license": "CC BY 4.0",
        "url": "https://opendatalab.com/OpenDataLab/PlantDoc",
    },
    "plantvillage": {
        "repo": "OpenDataLab/PlantVillage",
        "license": "CC0 1.0",
        "url": "https://opendatalab.com/OpenDataLab/PlantVillage",
    },
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_NAMES = {"train", "test", "val", "validation", "valid"}
IGNORED_DIRS = {"images", "image", "raw", "__macosx", "annotations", "labels"}

METADATA_FIELDS = [
    "dataset", "split", "class_id", "class_name", "source_path",
    "file_path", "width", "height", "license", "source_url", "sha256",
]


def setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("opendatalab_collector")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(log_dir / "collect.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def slugify(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", name)
    return name.strip("_") or "unknown"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_image(data: bytes, max_side: int = 1600, jpeg_quality: int = 92):
    with Image.open(io.BytesIO(data)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            img = img.convert("RGB")
        w, h = img.size
        scale = max_side / float(max(w, h))
        if scale < 1:
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), RESAMPLE)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=jpeg_quality, optimize=True)
        return out.getvalue(), img.size[0], img.size[1]


def safe_extract_zip(zip_path: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            target = (dest / member).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError(f"zip 路径不安全: {member}")
        z.extractall(dest)


def safe_extract_tar(tar_path: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as t:
        for member in t.getmembers():
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError(f"tar 路径不安全: {member.name}")
        t.extractall(dest)


def extract_archives(root: Path, logger: logging.Logger):
    """下载后自动解压 zip/tar，兼容部分数据集的压缩包结构。"""
    archives = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".zip", ".tar", ".gz", ".tgz"}
    ]
    for archive in archives:
        if archive.name.endswith(".tar.gz"):
            stem = archive.name[:-7]
        elif archive.suffix.lower() == ".tgz":
            stem = archive.stem
        else:
            stem = archive.stem
        dest = archive.parent / f"{stem}_extracted"
        if dest.exists():
            continue
        logger.info("解压: %s -> %s", archive, dest)
        try:
            if archive.suffix.lower() == ".zip":
                safe_extract_zip(archive, dest)
            else:
                safe_extract_tar(archive, dest)
        except Exception as e:
            logger.warning("解压失败 %s: %s", archive, e)


def find_images(root: Path):
    """返回 [(图片路径, 原始类别名, split)]。兼容 train/test/class 结构。"""
    items = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        if any(part.startswith(".") for part in path.parts):
            continue
        rel_parts = path.relative_to(root).parts
        split = "unknown"
        for part in rel_parts:
            if part.lower() in SPLIT_NAMES:
                split = "train" if part.lower().startswith("train") else (
                    "val" if part.lower().startswith("val") else "test"
                )
                break

        parent = path.parent.name
        if parent.lower() in SPLIT_NAMES or parent.lower() in IGNORED_DIRS:
            class_name = path.parent.parent.name if path.parent.parent != root else "unknown"
        else:
            class_name = parent

        if not class_name or class_name.lower() in IGNORED_DIRS:
            class_name = "unknown"
        items.append((path, class_name, split))
    return items


def organize(
    images,
    dataset_key: str,
    out_dir: Path,
    csv_path: Path,
    logger: logging.Logger,
    max_side: int = 1600,
    jpeg_quality: int = 92,
    min_side: int = 256,
):
    meta = DATASETS[dataset_key]
    seen_sha = set()
    rows = []
    counters = {}
    saved = 0

    for path, class_name, split in tqdm(images, desc=f"organize/{dataset_key}", unit="img"):
        try:
            raw = path.read_bytes()
            img_bytes, w, h = normalize_image(raw, max_side=max_side, jpeg_quality=jpeg_quality)
            if w < min_side or h < min_side:
                logger.info("跳过小图片 %sx%s: %s", w, h, path)
                continue

            sha = sha256_bytes(raw)
            if sha in seen_sha:
                logger.info("跳过重复图片: %s", path)
                continue
            seen_sha.add(sha)

            class_id = slugify(class_name)
            class_dir = out_dir / class_id
            class_dir.mkdir(parents=True, exist_ok=True)
            idx = counters.get(class_id, 0) + 1
            counters[class_id] = idx
            filename = f"{class_id}_{idx:05d}.jpg"
            file_path = class_dir / filename
            file_path.write_bytes(img_bytes)

            rows.append({
                "dataset": dataset_key,
                "split": split,
                "class_id": class_id,
                "class_name": class_name,
                "source_path": os.path.relpath(path, Path.cwd()),
                "file_path": os.path.relpath(file_path, Path.cwd()),
                "width": w,
                "height": h,
                "license": meta["license"],
                "source_url": meta["url"],
                "sha256": sha,
            })
            saved += 1
        except Exception as e:
            logger.warning("处理失败 %s: %s", path, e)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    logger.info("%s 整理完成: %d 张", dataset_key, saved)
    return saved


def main():
    parser = argparse.ArgumentParser(description="从 OpenDataLab 下载并整理农作物病害数据集")
    parser.add_argument("--dataset", choices=["plantdoc", "plantvillage", "all"], default="plantdoc")
    parser.add_argument("--target", default="data/raw", help="原始数据下载目录")
    parser.add_argument("--out", default="data/organized", help="整理后的图片目录")
    parser.add_argument("--metadata", default="data/metadata/metadata.csv")
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--min-side", type=int, default=256)
    parser.add_argument("--info", action="store_true", help="只查看数据集信息，不下载")
    parser.add_argument("--no-organize", action="store_true", help="只下载，不整理")
    args = parser.parse_args()

    log_dir = Path("data/logs")
    logger = setup_logging(log_dir)

    ak = os.getenv("OPENXLAB_AK", "")
    sk = os.getenv("OPENXLAB_SK", "")
    if not ak or not sk:
        print("错误：未配置 OpenDataLab AK/SK。")
        print("请在 https://opendatalab.com/ 注册，进入用户中心获取 AK/SK，然后设置：")
        print('  export OPENXLAB_AK="你的AK"')
        print('  export OPENXLAB_SK="你的SK"')
        return

    try:
        import openxlab
        from openxlab.dataset import get
        try:
            from openxlab.dataset import info
        except Exception:
            info = None
    except Exception as e:
        print(f"错误：未安装 openxlab，请先 pip install openxlab。详情：{e}")
        return

    try:
        openxlab.login(ak=ak, sk=sk)
    except Exception as e:
        print(f"OpenDataLab 登录失败：{e}")
        return

    keys = list(DATASETS) if args.dataset == "all" else [args.dataset]
    target_root = Path(args.target)
    out_root = Path(args.out)
    csv_path = Path(args.metadata)
    target_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    for key in keys:
        repo = DATASETS[key]["repo"]
        logger.info("数据集: %s (%s)", key, repo)
        if args.info:
            if info:
                try:
                    print(info(dataset_repo=repo))
                except Exception as e:
                    logger.warning("获取信息失败: %s", e)
            else:
                print("当前 openxlab 版本不支持 info，请直接下载。")
            continue

        target_dir = target_root / key
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            get(dataset_repo=repo, target_path=str(target_dir))
        except Exception as e:
            logger.error("下载失败 %s: %s", repo, e)
            continue

        extract_archives(target_dir, logger)

        if args.no_organize:
            logger.info("已下载到 %s（未整理）", target_dir)
            continue

        images = find_images(target_dir)
        logger.info("%s 找到图片: %d", key, len(images))
        if not images:
            logger.warning("%s 未找到图片，请检查下载目录结构: %s", key, target_dir)
            continue

        organize(
            images, key, out_root, csv_path, logger,
            max_side=args.max_side, jpeg_quality=args.jpeg_quality, min_side=args.min_side,
        )

    print("完成。")
    print(f"整理目录: {out_root}")
    print(f"元数据: {csv_path}")


if __name__ == "__main__":
    main()
