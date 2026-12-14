"""图像加密算法的评估指标。

所有指标接收 (H, W, 3) 的 uint8 图像数组；凡涉及"逐字节"比较的指标，
都把 R、G、B 三个通道的像素值放在一起统计。
"""
import numpy as np


def histogram(arr):
    """统计图像中 0~255 每个灰度级出现的次数（三个通道合并统计）。"""
    return np.bincount(np.asarray(arr).reshape(-1), minlength=256)


def entropy(arr):
    """信息熵（单位 bit）。8bit 图像的最大可能取值为 8，越接近 8 说明分布越均匀。"""
    counts = histogram(arr).astype(np.float64)
    prob = counts[counts > 0] / counts.sum()
    return float(-(prob * np.log2(prob)).sum())


def _adjacent_pairs(arr, direction, n_pairs, seed):
    """随机抽取 n_pairs 对相邻像素，返回 (x, y) 两个取值数组。

    direction 可取 'horizontal'（左右相邻）、'vertical'（上下相邻）、'diagonal'（对角相邻）。
    """
    if direction == "horizontal":
        left, right = arr[:, :-1], arr[:, 1:]
    elif direction == "vertical":
        left, right = arr[:-1], arr[1:]
    elif direction == "diagonal":
        left, right = arr[:-1, :-1], arr[1:, 1:]
    else:
        raise ValueError(f"未知方向: {direction}")
    left, right = left.reshape(-1), right.reshape(-1)
    rng = np.random.default_rng(seed)
    index = rng.choice(left.size, size=min(n_pairs, left.size), replace=False)
    return left[index].astype(np.float64), right[index].astype(np.float64)


def correlation(arr, direction="horizontal", n_pairs=3000, seed=2024):
    """相邻像素的相关系数。自然图像一般在 0.9 以上，理想密文应接近 0。"""
    x, y = _adjacent_pairs(np.asarray(arr), direction, n_pairs, seed)
    return float(np.corrcoef(x, y)[0, 1])


def adjacent_pairs(arr, direction="horizontal", n_pairs=2000, seed=7):
    """供绘图使用：对外返回抽样得到的相邻像素对。"""
    return _adjacent_pairs(np.asarray(arr), direction, n_pairs, seed)


def npcr(cipher1, cipher2):
    """像素值变化率（%）：两幅密文中取值不同的字节所占的比例。"""
    a = np.asarray(cipher1).reshape(-1)
    b = np.asarray(cipher2).reshape(-1)
    return float(np.mean(a != b) * 100)


def uaci(cipher1, cipher2):
    """归一化平均变化强度（%）：两幅密文的平均差值相对于最大可能差值 255 的比例。"""
    a = np.asarray(cipher1, dtype=np.float64)
    b = np.asarray(cipher2, dtype=np.float64)
    return float(np.mean(np.abs(a - b)) * 100 / 255)


def mse(a, b):
    """均方误差。"""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.mean(diff * diff))


def psnr(a, b):
    """峰值信噪比（dB）。两幅图像完全相同时返回 inf。"""
    err = mse(a, b)
    if err == 0:
        return float("inf")
    return float(10 * np.log10(255.0 ** 2 / err))
