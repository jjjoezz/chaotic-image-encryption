"""基于混沌映射的图像加密算法集合。

包含两种算法：
  - ArnoldCipher    算法一：基于 Arnold 猫映射的图像置乱加密
  - LogisticCipher  算法二：基于 Logistic 混沌映射的置乱-扩散加密

两种算法都提供 encrypt / decrypt 接口，输入输出均为 (H, W, 3) 的 uint8 数组。
"""
from .arnold import ArnoldCipher, arnold_period
from .logistic import LogisticCipher

__all__ = ["ArnoldCipher", "LogisticCipher", "arnold_period"]
