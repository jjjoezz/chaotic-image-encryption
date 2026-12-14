"""图像读写、密钥生成等公共工具函数。"""
import hashlib
import os
import random

import numpy as np
from PIL import Image

# Pillow 9.1 之后用 Image.Resampling.LANCZOS，之前用 Image.LANCZOS，这里做兼容
_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


def load_image(path, size=None):
    """读取图像，返回形状为 (H, W, 3)、类型为 uint8 的数组。

    参数
    ----
    path : str
        图像文件路径。加密图应保存为 PNG/BMP 等无损格式。
    size : int, 可选
        若给定边长 s，则把图像缩放为 s×s 的正方形。
    """
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size is not None:
            im = im.resize((size, size), _RESAMPLE)
        return np.asarray(im, dtype=np.uint8)


def save_image(arr, path):
    """把 (H, W, 3) 的 uint8 数组保存为图像文件，自动创建输出目录。"""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB").save(path)


def to_rgb_array(image):
    """把 文件路径 / PIL 图像 / ndarray 统一转换成 (H, W, 3) 的 uint8 数组。"""
    if isinstance(image, np.ndarray):
        arr = image
    elif isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"))
    else:
        arr = load_image(image)
    if arr.ndim == 2:  # 灰度图复制成三个通道
        arr = np.stack([arr] * 3, axis=-1)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def crop_to_square(arr):
    """取图像中心的正方形区域。Arnold 变换只定义在 N×N 的方阵上。"""
    h, w = arr.shape[:2]
    if h == w:
        return arr
    n = min(h, w)
    top, left = (h - n) // 2, (w - n) // 2
    return arr[top:top + n, left:left + n]


def image_digest(arr):
    """计算图像像素数据的 SHA-256，用于核对两次运行的输出是否逐字节一致。"""
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).hexdigest()


def random_key(algorithm, size=512, seed=None):
    """生成指定算法的一个随机密钥（字符串形式）。

    Arnold 的密钥是迭代次数 n，其取值范围与图像边长有关，因此需要给出 size。
    """
    # 不给 seed 时使用系统随机源，给出 seed 则生成可重复的密钥
    rng = random.SystemRandom() if seed is None else random.Random(seed)
    if algorithm == "arnold":
        from .arnold import arnold_period

        return str(rng.randrange(1, arnold_period(size)))
    if algorithm == "logistic":
        return "".join(rng.choice("0123456789abcdef") for _ in range(32))
    raise ValueError(f"未知算法: {algorithm}")
