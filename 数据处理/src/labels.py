"""标签口径表：原始文件夹名 -> 统一类别名 / 作物 / 病害 / 是否健康。"""

from pathlib import Path

# raw_label: (canonical_label, crop, disease, is_healthy)
LABEL_MAP = {
    # ---------------- PlantDoc ----------------
    "Apple Scab Leaf": ("Apple scab", "Apple", "scab", False),
    "Apple leaf": ("Apple healthy", "Apple", "healthy", True),
    "Apple rust leaf": ("Apple rust", "Apple", "rust", False),
    "Bell_pepper leaf": ("Bell pepper healthy", "Bell pepper", "healthy", True),
    "Bell_pepper leaf spot": ("Bell pepper spot", "Bell pepper", "bacterial spot", False),
    "Blueberry leaf": ("Blueberry healthy", "Blueberry", "healthy", True),
    "Cherry leaf": ("Cherry healthy", "Cherry", "healthy", True),
    "Corn Gray leaf spot": ("Corn gray leaf spot", "Corn", "gray leaf spot", False),
    "Corn leaf blight": ("Corn leaf blight", "Corn", "leaf blight", False),
    "Corn rust leaf": ("Corn rust", "Corn", "rust", False),
    "grape leaf": ("Grape healthy", "Grape", "healthy", True),
    "grape leaf black rot": ("Grape black rot", "Grape", "black rot", False),
    "Peach leaf": ("Peach healthy", "Peach", "healthy", True),
    "Potato leaf early blight": ("Potato early blight", "Potato", "early blight", False),
    "Potato leaf late blight": ("Potato late blight", "Potato", "late blight", False),
    "Raspberry leaf": ("Raspberry healthy", "Raspberry", "healthy", True),
    "Soyabean leaf": ("Soybean healthy", "Soybean", "healthy", True),
    "Squash Powdery mildew leaf": ("Squash powdery mildew", "Squash", "powdery mildew", False),
    "Strawberry leaf": ("Strawberry healthy", "Strawberry", "healthy", True),
    "Tomato Early blight leaf": ("Tomato early blight", "Tomato", "early blight", False),
    "Tomato Septoria leaf spot": ("Tomato Septoria leaf spot", "Tomato", "Septoria leaf spot", False),
    "Tomato leaf": ("Tomato healthy", "Tomato", "healthy", True),
    "Tomato leaf bacterial spot": ("Tomato bacterial spot", "Tomato", "bacterial spot", False),
    "Tomato leaf late blight": ("Tomato late blight", "Tomato", "late blight", False),
    "Tomato leaf mosaic virus": ("Tomato mosaic virus", "Tomato", "mosaic virus", False),
    "Tomato leaf yellow virus": ("Tomato yellow leaf curl virus", "Tomato", "yellow leaf curl virus", False),
    "Tomato mold leaf": ("Tomato mold", "Tomato", "mold", False),
    "Tomato two spotted spider mites leaf": ("Tomato spider mites", "Tomato", "spider mites", False),
    # ---------------- RiceLeaf ----------------
    "Bacterial leaf blight": ("Rice bacterial leaf blight", "Rice", "bacterial leaf blight", False),
    "Brown spot": ("Rice brown spot", "Rice", "brown spot", False),
    "Leaf smut": ("Rice leaf smut", "Rice", "leaf smut", False),
}

# 人工确认的作物顺序，仅用于图表排序
CROP_ORDER = [
    "Apple", "Bell pepper", "Blueberry", "Cherry", "Corn", "Grape", "Peach",
    "Potato", "Raspberry", "Rice", "Soybean", "Squash", "Strawberry", "Tomato",
]

RICE_GROUP_SUFFIXES = ["_flip_rotate_90", "_flip", "_rotate_90"]


def get_label(raw_label: str) -> dict:
    """返回统一标签信息；未登记标签直接报错，避免静默丢类。"""
    if raw_label not in LABEL_MAP:
        raise KeyError(f"标签未登记：{raw_label!r}，请先在 src/labels.py 的 LABEL_MAP 中补充")
    label, crop, disease, healthy = LABEL_MAP[raw_label]
    return {"label": label, "crop": crop, "disease": disease, "healthy": bool(healthy)}


def is_known(raw_label: str) -> bool:
    return raw_label in LABEL_MAP


def rice_group_stem(filename: str) -> str:
    """去掉水稻数据集的 _flip/_rotate_90 等后缀，得到原图分组名。"""
    stem = Path(filename).stem
    low = stem.lower()
    for suffix in RICE_GROUP_SUFFIXES:
        if low.endswith(suffix.lower()):
            return stem[: -len(suffix)]
    return stem
