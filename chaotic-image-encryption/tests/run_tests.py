"""自测脚本：用小图快速检查两种算法的加解密与评估指标是否正常。

运行方式（任选其一）：
    python tests/run_tests.py        # 不需要安装 pytest
    pytest                           # 如果安装了 pytest
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from imgcipher import ArnoldCipher, LogisticCipher, arnold_period  # noqa: E402
from imgcipher.attacks import bruteforce_arnold, chosen_plaintext_attack, permutation_decrypt  # noqa: E402
from imgcipher.metrics import entropy, npcr, psnr, uaci  # noqa: E402
from imgcipher.utils import load_image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = "5be2c07a9f14d3638a0e6b7d21cf4a58"


def small_image():
    return load_image(os.path.join(HERE, "..", "data", "astronaut.png"), size=128)


def test_arnold_period():
    assert arnold_period(2) == 3 and arnold_period(128) == 96


def test_arnold_roundtrip():
    plain = small_image()
    cipher = ArnoldCipher(7)
    decrypted = cipher.decrypt(cipher.encrypt(plain))
    assert np.array_equal(decrypted, plain)


def test_arnold_rejects_key_out_of_range():
    try:
        ArnoldCipher(96).encrypt(small_image())
    except ValueError:
        return
    raise AssertionError("密钥超出周期范围时应当报错")


def test_logistic_roundtrip():
    plain = small_image()
    cipher = LogisticCipher(KEY)
    assert np.array_equal(cipher.decrypt(cipher.encrypt(plain)), plain)


def test_logistic_non_square_image():
    plain = load_image(os.path.join(HERE, "..", "data", "chelsea.png"))  # 451×300，非正方形
    assert plain.shape[:2] == (300, 451)
    cipher = LogisticCipher(KEY)
    assert np.array_equal(cipher.decrypt(cipher.encrypt(plain)), plain)


def test_logistic_wrong_key_fails():
    plain = small_image()
    cipher = LogisticCipher(KEY)
    encrypted = cipher.encrypt(plain)
    for bit in (1 << 127, 1 << 96, 1 << 64, 1 << 32, 1):  # 4 个密钥字各改 1 位
        wrong = LogisticCipher("%032x" % (int(KEY, 16) ^ bit)).decrypt(encrypted)
        assert psnr(plain, wrong) < 12


def test_logistic_statistics():
    plain = small_image()
    encrypted = LogisticCipher(KEY).encrypt(plain)
    assert entropy(encrypted) > 7.99
    changed = plain.copy()
    changed[3, 4] ^= 1
    other = LogisticCipher(KEY).encrypt(changed)
    assert npcr(encrypted, other) > 99 and uaci(encrypted, other) > 33


def test_chosen_plaintext_attack_breaks_arnold():
    plain = small_image()
    oracle = ArnoldCipher(13).encrypt           # 攻击者只能调用加密函数，不知道密钥 13
    encrypted = oracle(plain)
    permutation = chosen_plaintext_attack(oracle, plain.shape)
    assert np.array_equal(permutation_decrypt(encrypted, permutation), plain)


def test_bruteforce_breaks_arnold():
    plain = small_image()
    encrypted = ArnoldCipher(13).encrypt(plain)
    result = bruteforce_arnold(encrypted)
    assert result["key"] == 13 and np.array_equal(result["recovered"], plain)


if __name__ == "__main__":
    failures = 0
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            try:
                func()
                print(f"通过  {name}")
            except AssertionError as error:
                failures += 1
                print(f"失败  {name}: {error}")
    sys.exit(1 if failures else 0)
