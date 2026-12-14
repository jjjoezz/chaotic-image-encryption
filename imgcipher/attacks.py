"""针对图像加密算法的攻击实验。

按照 Kerckhoffs 假设，攻击者完全掌握算法细节，只是不知道密钥。
下面的函数把攻击者看作只能调用加密机的黑盒，考察它在不知道密钥时能走多远。
"""
import time

import numpy as np

from .arnold import ArnoldCipher, arnold_period
from .metrics import correlation, psnr


def _smoothness(image):
    """图像"平滑度"打分：水平、垂直、对角三个方向相邻像素相关系数之和。

    自然图像在三个方向上都很平滑（接近 3），置乱图接近 0，可以用来判断图像是否已被恢复。
    """
    return sum(correlation(image, direction) for direction in ("horizontal", "vertical", "diagonal"))


def bruteforce_arnold(cipher_image):
    """穷举攻击：破解 Arnold 猫映射加密。

    猫映射是周期变换，周期 T 只与图像边长有关，攻击者可以直接算出来。
    对密文连续做 k 次正向变换，当 k = T - n 时恰好得到原图，因此最多尝试 T-1 次必成功。
    每个候选结果用 _smoothness 打分，得分最高（三个方向都最平滑）的那个就是原图。

    返回字典，包含：
      recovered   恢复出的图像
      key         恢复出的密钥 n
      trials      恢复原图所需的尝试次数 k
      curve       每次尝试的得分（用于绘图）
      seconds     遍历全部 T-1 个候选所用的总时间
      period      周期 T
    """
    side = cipher_image.shape[0]
    period = arnold_period(side)
    start = time.perf_counter()
    candidates, curve = [], []
    for k in range(1, period):  # 对密文做 k 次正向变换，等价于用 k 作为密钥再"加密"一次
        candidates.append(ArnoldCipher(k).encrypt(cipher_image))
        curve.append(_smoothness(candidates[-1]))
    best = int(np.argmax(curve))  # 下标从 0 开始，对应尝试次数 k = best + 1
    return {
        "recovered": candidates[best],
        "key": period - 1 - best,
        "trials": best + 1,
        "curve": np.array(curve),
        "seconds": time.perf_counter() - start,
        "period": period,
    }


def chosen_plaintext_attack(encrypt, shape):
    """选择明文攻击：恢复"仅置乱"加密器的等效密钥（即完整的置换表）。

    置乱只是把字节换位置，不改变字节的取值，攻击者可以利用这一点：
    给每个字节位置编号 0 ~ L-1，把编号的二进制第 j 位（0 或 255）做成一张图像送去加密，
    一共需要 m = ceil(log2 L) 张。把 m 张密文在位置 i 上的二进制位拼起来，
    就知道"密文位置 i 上原来放的是哪个编号"，于是得到完整的置换表。

    参数 encrypt 是加密机的加密函数（密钥对攻击者不可见）。
    返回长度为 L 的数组 perm，满足 encrypt(img).reshape(-1) == img.reshape(-1)[perm]。
    """
    length = int(np.prod(shape))
    n_images = (length - 1).bit_length()
    labels = np.zeros(length, dtype=np.int64)
    positions = np.arange(length, dtype=np.int64)
    for j in range(n_images):
        plain = ((positions >> j) & 1).astype(np.uint8) * 255
        cipher = np.asarray(encrypt(plain.reshape(shape))).reshape(-1)
        labels |= (cipher > 127).astype(np.int64) << j
    return labels


def permutation_decrypt(cipher_image, permutation):
    """攻击者利用恢复出的置换表解密任意密文：把每个字节放回原来的位置。"""
    cipher = np.asarray(cipher_image).reshape(-1)
    permutation = np.asarray(permutation)
    if permutation.size != cipher.size or not np.array_equal(np.sort(permutation), np.arange(cipher.size)):
        raise ValueError("恢复出的置换表不合法（取值越界或有重复），攻击失败")
    plain = np.empty_like(cipher)
    plain[permutation] = cipher
    return plain.reshape(np.asarray(cipher_image).shape)


def crop_attack(cipher_image, fraction=16):
    """裁剪攻击：把密文中心 1/fraction 的正方形区域置零，模拟传输中的数据丢失。"""
    cipher = np.array(cipher_image, copy=True)
    h, w = cipher.shape[:2]
    side = int(round((h * w / fraction) ** 0.5))
    top, left = (h - side) // 2, (w - side) // 2
    cipher[top:top + side, left:left + side] = 0
    return cipher


def noise_attack(cipher_image, ratio=0.01, seed=3):
    """噪声攻击：把 ratio 比例的像素替换成随机字节，模拟信道噪声污染。"""
    cipher = np.array(cipher_image, copy=True)
    h, w = cipher.shape[:2]
    rng = np.random.default_rng(seed)
    mask = rng.random((h, w)) < ratio
    cipher[mask] = rng.integers(0, 256, size=(int(mask.sum()), 3), dtype=np.uint8)
    return cipher


def bruteforce_cost(seconds_per_trial, key_space):
    """估算穷举攻击的期望耗时（年）：平均需要尝试密钥空间的一半。"""
    return seconds_per_trial * key_space / 2 / (365.25 * 24 * 3600)


def attack_summary(plain, cipher, decrypt_fn, label):
    """对密文做某种破坏后再用正确密钥解密，返回恢复图像及其相对原图的 PSNR。"""
    recovered = decrypt_fn(cipher)
    return {"label": label, "recovered": recovered, "psnr": psnr(plain, recovered)}
