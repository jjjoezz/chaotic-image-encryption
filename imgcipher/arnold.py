"""算法一：基于 Arnold 猫映射的图像置乱加密。

Arnold 变换（猫映射）是定义在 N×N 方阵上的坐标变换：

        [x']   [1 1] [x]        (mod N)
        [y'] = [1 2] [y]

矩阵的行列式为 1，因此它是 N×N 位置集合上的一个双射（一一对应）。
加密就是把每个像素搬到新位置，重复 n 次；解密则使用逆变换。
算法只改变像素的位置，不改变像素的取值，所以属于"仅置乱"加密。
"""
import numpy as np

from .utils import crop_to_square, to_rgb_array

# 标准 Arnold 猫映射矩阵，det(A) = 1
_ARNOLD = np.array([[1, 1], [1, 2]], dtype=np.int64)


def arnold_matrix_power(n, N):
    """用快速幂计算 A 的 n 次幂并对 N 取模。"""
    result = np.eye(2, dtype=np.int64)
    base = _ARNOLD.copy()
    while n > 0:
        if n & 1:
            result = result @ base % N
        base = base @ base % N
        n >>= 1
    return result


def arnold_period(N):
    """猫映射在 N×N 图像上的最小正周期 T，即 A^T ≡ I (mod N) 的最小正整数。

    周期只由图像边长 N 决定：对同一幅图连续变换 T 次会得到原图。
    """
    matrix = _ARNOLD.copy()
    identity = np.eye(2, dtype=np.int64)
    period = 1
    while not np.array_equal(matrix, identity):
        matrix = matrix @ _ARNOLD % N
        period += 1
    return period


def _source_index(matrix, N):
    """根据 2×2 坐标变换矩阵生成查表用的下标数组。

    返回长度为 N*N 的数组 idx，满足  out.reshape(-1, 3) = img.reshape(-1, 3)[idx]，
    即输出图像 (y', x') 处的像素取自输入图像 matrix @ (x', y') (mod N) 处。
    """
    ys, xs = np.mgrid[0:N, 0:N]  # 输出图像每个位置的坐标
    src_x = (matrix[0, 0] * xs + matrix[0, 1] * ys) % N
    src_y = (matrix[1, 0] * xs + matrix[1, 1] * ys) % N
    return (src_y * N + src_x).reshape(-1)


class ArnoldCipher:
    """基于 Arnold 猫映射的图像加密器，密钥为迭代次数 n（正整数）。"""

    def __init__(self, key):
        if isinstance(key, str):
            key = int(key)
        if not isinstance(key, (int, np.integer)) or key < 1:
            raise ValueError("Arnold 算法的密钥必须是正整数（迭代次数 n）")
        self.n = int(key)

    def encrypt(self, image):
        """加密：对每个像素坐标做 n 次 Arnold 变换，得到密文图像。"""
        img = crop_to_square(to_rgb_array(image))
        n_side = img.shape[0]
        period = arnold_period(n_side)
        if self.n >= period:
            raise ValueError(
                f"密钥 n={self.n} 超出范围：{n_side}×{n_side} 图像上猫映射的周期 T={period}，"
                f"n 应取 1~{period - 1} 之间的整数"
            )
        # 输出位置 (x', y') 上的像素来自输入图像的 A^{-n}(x', y') 处，
        # 而 A^{-n} = A^{T-n}，所以只需再做 T-n 次正向变换即可求出逆矩阵。
        inverse = arnold_matrix_power(period - self.n, n_side)
        return img.reshape(-1, 3)[_source_index(inverse, n_side)].reshape(img.shape)

    def decrypt(self, image):
        """解密：使用逆变换 A^{-n}，等价于对密文做 n 次正向变换。"""
        img = crop_to_square(to_rgb_array(image))
        n_side = img.shape[0]
        forward = arnold_matrix_power(self.n, n_side)
        return img.reshape(-1, 3)[_source_index(forward, n_side)].reshape(img.shape)
