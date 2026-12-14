"""算法二：基于 Logistic 混沌映射的置乱-扩散图像加密。

Logistic 映射是一维混沌系统：  x_{k+1} = mu * x_k * (1 - x_k)。
mu 取 3.99 时系统处于混沌状态，对初值极其敏感，产生的序列看上去像随机序列，
但完全由初值决定，因此只要收发双方共享初值，就能生成相同的"随机"序列。

128bit 密钥划分成 4 个 32bit 的字 w1~w4，分别作为 4 条混沌序列的初值：
  w1 -> 置乱表        把字节的位置打乱
  w2 -> 前向扩散密钥流
  w3 -> 后向扩散密钥流
  w4 -> 分组偏移序列   为每个扩散分组提供一个互不相同的随机偏移

加密分两步：
  1) 置乱：利用混沌序列对字节重新排序，打乱像素位置；
  2) 扩散：把字节序列分成若干分组，每个分组用混沌密钥流做逐字节异或链。
     分组的混沌初值 = 密钥初值 + 链入字/2^32 + 分组偏移（模 1）。
     "链入字"取自相邻分组边界的 4 个字节（密文反馈），它把本组的变化传给下一组，
     使一个字节的改变扩散到后面所有分组。
     先从前向后、再从后向前各扩散一遍，保证一个字节的改变会波及整幅密文。
"""
import array

import numpy as np

from .utils import to_rgb_array

MU = 3.99            # Logistic 映射参数：公开的算法参数，取值位于混沌区
N0 = 100             # 每次设定混沌初值后，丢弃序列开头的过渡段长度
BLOCK = 1024         # 扩散时每个分组包含的字节数
CHAIN = 4            # 链入字包含的字节数（32bit）
IV_F = 0x6A09E667    # 前向扩散第一个分组的链入字（公开常数）
IV_B = 0xBB67AE85    # 后向扩散第一个分组的链入字（公开常数）
KEY_BITS = 128


def chaotic_sequence(state, length):
    """从状态 state 出发迭代 Logistic 映射，丢弃前 N0 个值，返回随后的 length 个值。"""
    mu = MU
    x = state
    if x <= 0.0 or x >= 1.0:
        x = 2.0 ** -32  # 初值恰好为 0 时会永远停在不动点，这里把它挪开
    for _ in range(N0):
        x = mu * x * (1.0 - x)
    seq = array.array("d")
    append = seq.append
    for _ in range(length):
        x = mu * x * (1.0 - x)
        append(x)
    return np.frombuffer(seq, dtype=np.float64)


def expand_key(key):
    """密钥扩展：把 128bit 密钥划分成 4 个 32bit 的字，各自映射成 (0, 1) 内的混沌初值。

    返回 (x0, y0, z0, t0)，分别对应置乱、前向扩散、后向扩散和分组偏移 4 条混沌序列。
    密钥的 128 个比特全都参与运算，改动任何一位都会改变混沌初值。
    """
    words = [(key >> (32 * (3 - i))) & 0xFFFFFFFF for i in range(4)]
    return tuple((w + 0.5) / 2 ** 32 for w in words)  # 加 0.5 保证初值严格落在 (0, 1) 内


def permutation(x0, length):
    """置乱表：混沌序列从小到大排序，名次就是该字节在输出中的新位置。"""
    return np.argsort(chaotic_sequence(x0, length), kind="stable")


def chain_word(chunk):
    """把分组边界处的几个字节（chunk）按大端拼成一个整数，作为相邻分组的链入字。

    链入字取 4 个字节而不是 1 个字节：明文改动后，链入字的差值恰好为 0 的概率
    从 1/256 降到 2^-32，扩散的"级联"才不会在某个分组中途断掉。
    """
    return int.from_bytes(bytes(chunk), "big")


def block_keystream(initial, chain, offset):
    """生成一个分组的密钥流（BLOCK 个字节）。

    分组的混沌初值由三部分相加、再对 1 取模得到：
      initial          密钥给出的初值
      chain / 2^32     链入字，即来自相邻分组的"密文反馈"，使密钥流随密文而变
      offset           本分组的随机偏移（来自 w4 的混沌序列），使各分组密钥流互不相同
    初值只与本分组及其相邻分组有关、不在分组之间累积，
    所以密文出错只会影响所在及相邻的分组，不会扩散到整幅图像。
    """
    seq = chaotic_sequence((initial + chain / 2 ** 32 + offset) % 1.0, BLOCK)
    return np.floor(seq * 256).astype(np.uint8)


class LogisticCipher:
    """基于 Logistic 混沌映射的置乱-扩散图像加密器。

    密钥为 128bit，可以用 32 位十六进制字符串或整数表示，例如
    '5be2c07a9f14d3638a0e6b7d21cf4a58'。
    """

    def __init__(self, key):
        if isinstance(key, str):
            key = key.strip()
            if len(key) != KEY_BITS // 4 or any(c not in "0123456789abcdefABCDEF" for c in key):
                raise ValueError("Logistic 算法的密钥应为 32 位十六进制字符串（128bit）")
            key = int(key, 16)
        if not isinstance(key, (int, np.integer)) or not 0 <= key < 2 ** KEY_BITS:
            raise ValueError("Logistic 算法的密钥应为 128bit 整数")
        self.key = int(key)

    @staticmethod
    def _blocks(size):
        """返回各分组的 (起始下标, 结束下标, 序号)。"""
        return [(start, min(start + BLOCK, size), start // BLOCK) for start in range(0, size, BLOCK)]

    def _material(self, size):
        """根据密钥生成本次加解密要用的全部材料：置乱表、分组偏移、两条扩散初值。"""
        x0, y0, z0, t0 = expand_key(self.key)
        offsets = chaotic_sequence(t0, -(-size // BLOCK))  # 每个分组一个偏移值
        return permutation(x0, size), offsets, y0, z0

    def _forward(self, mixed, initial, offsets):
        """前向扩散。out[i] = mixed[i] ^ k[i] ^ out[i-1]，分组之间用异或链首尾相接。"""
        out = np.empty(mixed.size, dtype=np.uint8)
        chain = IV_F
        for start, end, index in self._blocks(mixed.size):
            block = mixed[start:end] ^ block_keystream(initial, chain, offsets[index])[:end - start]
            # 异或链展开后是"异或前缀和"，用 accumulate 一次算完，不必逐字节循环
            out[start:end] = np.bitwise_xor.accumulate(block, dtype=np.uint8) ^ (chain & 0xFF)
            chain = chain_word(out[max(start, end - CHAIN):end])  # 本组末尾 4 个字节作为下一组的链入字
        return out

    def _backward(self, values, initial, offsets):
        """后向扩散。out[i] = values[i] ^ k[i] ^ out[i+1]，从序列末尾往前处理。"""
        out = np.empty(values.size, dtype=np.uint8)
        chain = IV_B
        for start, end, index in reversed(self._blocks(values.size)):
            block = values[start:end] ^ block_keystream(initial, chain, offsets[index])[:end - start]
            out[start:end] = np.bitwise_xor.accumulate(block[::-1], dtype=np.uint8)[::-1] ^ (chain & 0xFF)
            chain = chain_word(out[start:start + CHAIN])  # 本组开头 4 个字节作为左边分组的链入字
        return out

    def encrypt(self, image):
        """加密：置乱 -> 前向扩散 -> 后向扩散。"""
        img = to_rgb_array(image)
        plain = img.reshape(-1)  # 把 H×W×3 的图像展开成长度为 L 的字节序列
        permutation_, offsets, y0, z0 = self._material(plain.size)
        mixed = plain[permutation_]                              # 1) 置乱
        forward = self._forward(mixed, y0, offsets)              # 2) 前向扩散
        return self._backward(forward, z0, offsets).reshape(img.shape)  # 3) 后向扩散

    def decrypt(self, image):
        """解密：后向逆扩散 -> 前向逆扩散 -> 逆置乱。"""
        img = to_rgb_array(image)
        cipher = img.reshape(-1)
        permutation_, offsets, y0, z0 = self._material(cipher.size)
        size = cipher.size

        # 1) 后向扩散的逆：forward[i] = cipher[i] ^ k[i] ^ cipher[i+1]。
        #    链入字取自右边一组开头的 4 个密文字节（最后一组用常数 IV_B），
        #    解密方可以直接读到，所以密钥流能够原样重新生成。
        forward = np.empty(size, dtype=np.uint8)
        for start, end, index in reversed(self._blocks(size)):
            chain = chain_word(cipher[end:end + CHAIN]) if end < size else IV_B  # 右边一组的开头 4 字节
            block = cipher[start:end]
            keystream = block_keystream(z0, chain, offsets[index])[:end - start]
            forward[start:end] = block ^ keystream ^ np.append(block[1:], chain & 0xFF)

        # 2) 前向扩散的逆：mixed[i] = forward[i] ^ k[i] ^ forward[i-1]，
        #    链入字取自左边一组末尾的 4 个中间值（第一组用常数 IV_F）。
        mixed = np.empty(size, dtype=np.uint8)
        for start, end, index in self._blocks(size):
            chain = chain_word(forward[start - CHAIN:start]) if start > 0 else IV_F  # 左边一组的末尾 4 字节
            block = forward[start:end]
            keystream = block_keystream(y0, chain, offsets[index])[:end - start]
            mixed[start:end] = block ^ keystream ^ np.append(chain & 0xFF, block[:-1])

        # 3) 逆置乱：加密时 mixed[i] = plain[permutation[i]]，这里把每个字节放回原位
        plain = np.empty(size, dtype=np.uint8)
        plain[permutation_] = mixed
        return plain.reshape(img.shape)


def linear_chain_encrypt(plain, key):
    """对照版本：置乱 + 不带密文反馈的线性异或扩散链（仅用于实验对比，不安全）。

    这里链入值固定为初值、密钥流只由密钥决定。异或链是线性的，
    明文的一个微小改变只会"原样"传到后面的所有位置，不会被放大成随机差值。
    """
    x0, y0, _, _ = expand_key(LogisticCipher(key).key)
    mixed = plain.reshape(-1)[permutation(x0, plain.size)]
    seq = chaotic_sequence(y0, mixed.size)
    keystream = np.floor(seq * 256).astype(np.uint8)
    forward = np.bitwise_xor.accumulate(mixed ^ keystream, dtype=np.uint8) ^ (IV_F & 0xFF)
    cipher = np.bitwise_xor.accumulate((forward ^ keystream[::-1])[::-1], dtype=np.uint8)
    return (cipher[::-1] ^ (IV_B & 0xFF)).reshape(plain.shape)
