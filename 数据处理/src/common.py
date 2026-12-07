"""公共工具：路径、图像读写、哈希、统计图样式、Markdown 表格。"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".mpo"}


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(cfg_path.resolve())
    cfg["_root"] = str(PROJECT_ROOT)
    return cfg


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def out_dir(cfg: dict, step: str) -> Path:
    p = resolve(cfg["paths"]["outputs"]) / step
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir(cfg: dict, *parts: str) -> Path:
    p = resolve(cfg["paths"]["data"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def slugify(text: str, max_len: int = 60) -> str:
    s = str(text).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:max_len] or "item"


def md5_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def read_image_info(path: str | Path) -> dict:
    """解码并返回宽高/模式/真实格式；失败时 ok=False。"""
    try:
        with Image.open(path) as im:
            im.load()
            im2 = ImageOps.exif_transpose(im)
            width, height = im2.size
            mode = im2.mode
            fmt = (im.format or Path(path).suffix.lstrip(".")).upper()
        return {
            "readable": True, "width": int(width), "height": int(height),
            "mode": mode, "format": fmt, "error": "",
        }
    except Exception as exc:  # noqa: BLE001 - 需要记录任意解码异常
        return {
            "readable": False, "width": None, "height": None,
            "mode": "", "format": "", "error": f"{type(exc).__name__}: {exc}",
        }


def open_rgb(path: str | Path, size: int | None = None) -> Image.Image:
    """打开图片 -> EXIF 方向校正 -> RGB（透明底合成白底）-> 可选 letterbox。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        if size:
            im = letterbox(im, size)
        return im.copy()


def letterbox(im: Image.Image, size: int, fill: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """等比缩放后居中补白，避免细长叶片被裁掉。"""
    w, h = im.size
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def save_jpeg(im: Image.Image, path: str | Path, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, format="JPEG", quality=quality, optimize=True)


def dhash64(path: str | Path) -> int:
    """8x8 差异哈希，用于近重复筛查。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def blur_score(path: str | Path) -> float:
    """拉普拉斯方差，越大越清晰；统一缩到短边<=256 再算。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        im.thumbnail((256, 256), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * arr[1:-1, 1:-1]
        + arr[:-2, 1:-1] + arr[2:, 1:-1]
        + arr[1:-1, :-2] + arr[1:-1, 2:]
    )
    return float(lap.var())


def hsv_mean(path: str | Path) -> tuple[float, float, float]:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((128, 128), Image.Resampling.LANCZOS)
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    return tuple(float(x) for x in hsv.reshape(-1, 3).mean(axis=0))


def assign_group_splits(df: pd.DataFrame, val_ratio: float, test_ratio: float, seed: int,
                        label_col: str = "label", group_col: str = "group_id") -> dict[str, str]:
    """按分组做分层 train/val/test 划分，返回 group_id -> split。"""
    rng = np.random.default_rng(seed)
    mapping: dict[str, str] = {}
    for _, part in df.groupby(label_col):
        groups = np.array(sorted(part[group_col].astype(str).unique()))
        rng.shuffle(groups)
        n = len(groups)
        n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_ratio))) if n - n_test >= 2 else 0
        if n - n_test - n_val < 1:
            n_val = max(0, n - n_test - 1)
        for i, gid in enumerate(groups):
            if i < n_test:
                mapping[gid] = "test"
            elif i < n_test + n_val:
                mapping[gid] = "val"
            else:
                mapping[gid] = "train"
    return mapping


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.bbox"] = "tight"
    return plt


def md_table(df: pd.DataFrame, float_fmt: str = "{:.2f}") -> str:
    """不依赖 tabulate 的 Markdown 表格。"""
    if df is None or len(df) == 0:
        return "（空表）"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else float_fmt.format(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v):,}")
            elif pd.isna(v):
                cells.append("")
            else:
                cells.append(str(v).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fmt_int(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


def pct(a, b) -> float:
    return 0.0 if not b else 100.0 * a / b


def human_mb(n_bytes: float) -> str:
    return f"{n_bytes / (1024 ** 2):.1f} MB"


def safe_ratio(a, b) -> float:
    if not b:
        return math.inf
    return a / b
