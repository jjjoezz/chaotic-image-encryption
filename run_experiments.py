"""一键复现报告中的全部实验。

用法：
    python run_experiments.py                      # 运行全部实验，约 1 分钟
    python run_experiments.py --only timing attack  # 只运行名称含这些关键字的实验

输出保存在 output/ 目录：
    figures/      报告中使用的实验结果图（PNG，300 dpi）
    images/       加密图、解密图等示例图像
    metrics.json  全部数值指标（使用 --only 时写到 metrics_partial.json，不覆盖完整结果）
"""
import argparse
import json
import os
import platform
import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib as mpl  # noqa: E402

from imgcipher import ArnoldCipher, LogisticCipher, arnold_period  # noqa: E402
from imgcipher.attacks import (  # noqa: E402
    bruteforce_arnold, bruteforce_cost, chosen_plaintext_attack, crop_attack, noise_attack,
    permutation_decrypt,
)
from imgcipher.logistic import KEY_BITS, linear_chain_encrypt  # noqa: E402
from imgcipher.metrics import adjacent_pairs, correlation, entropy, npcr, psnr, uaci  # noqa: E402
from imgcipher.utils import load_image, save_image  # noqa: E402

KEY_ARNOLD = 5
KEY_LOGISTIC = "5be2c07a9f14d3638a0e6b7d21cf4a58"
CHANGED_PIXEL = (256, 255)  # 差分攻击实验中改动位置的坐标 (y, x)；选这里是为了让被搬走的像素不落在密文边缘，便于在图中标出
DPI = 300
WIDTH = 6.4  # 图宽（英寸），与报告版心宽度相当
DIRECTIONS = (("水平", "horizontal"), ("垂直", "vertical"), ("对角", "diagonal"))


def setup_style():
    """统一绘图风格：西文用 Times New Roman，中文回落到黑体。"""
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimHei", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 10.5,     # 图片插入报告后宽度会缩小到 6.4 英寸的 70%~90%，这里把字号相应放大
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": DPI,
    })


def save(fig, out, name):
    path = os.path.join(out, "figures", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  已生成 {os.path.relpath(path, HERE)}")


def image_grid(panels, titles, ncols, out, name, notes=None, marks=None):
    """把若干幅图像排成网格。titles 为 None 的位置只显示 notes 里的说明文字。

    marks 形如 {面板序号: [(y, x), ...]}，用红色圆圈标出这些像素的位置。
    """
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(WIDTH, WIDTH * nrows / ncols), constrained_layout=True)
    axes = axes.reshape(nrows, ncols)
    for index, (ax, image, title) in enumerate(zip(axes.ravel(), panels, titles)):
        if title is None:  # 空白面板，只写说明
            ax.set_axis_off()
            ax.text(0.5, 0.5, notes[index], ha="center", va="center", transform=ax.transAxes, fontsize=11.5, linespacing=1.6)
            continue
        ax.imshow(image)
        ax.set_axis_off()
        ax.set_title(title, linespacing=1.35)
    for index, positions in (marks or {}).items():  # 标出需要提醒读者注意的位置
        ax = axes.ravel()[index]
        ax.scatter([x for _, x in positions], [y for y, _ in positions], s=230, facecolors="none",
                   edgecolors="red", linewidths=1.4)
    save(fig, out, name)


def corr_values(image):
    return {key: correlation(image, direction) for key, direction in DIRECTIONS}


# ---------------------------------------------------------------------------
# 实验 1：加解密结果与密钥敏感性
# ---------------------------------------------------------------------------
def exp_roundtrip(plain, enc_a, enc_l, out):
    dec_a = ArnoldCipher(KEY_ARNOLD).decrypt(enc_a)
    dec_l = LogisticCipher(KEY_LOGISTIC).decrypt(enc_l)
    wrong_key = "%032x" % (int(KEY_LOGISTIC, 16) ^ (1 << 64))  # 把密钥第 2 个字的最低位取反
    dec_wrong = LogisticCipher(wrong_key).decrypt(enc_l)
    for name, image in (("enc_arnold", enc_a), ("enc_logistic", enc_l), ("dec_arnold", dec_a),
                        ("dec_logistic", dec_l), ("dec_wrong_key", dec_wrong)):
        save_image(image, os.path.join(out, "images", name + ".png"))
    wrong_psnr = psnr(plain, dec_wrong)
    image_grid(
        [plain, enc_a, enc_l, dec_a, dec_l, dec_wrong],
        ["(a) 原图", f"(b) Arnold 加密（n = {KEY_ARNOLD}）", "(c) Logistic 加密",
         "(d) Arnold 解密", "(e) Logistic 解密", f"(f) 错误密钥解密\nPSNR = {wrong_psnr:.2f} dB"],
        ncols=3, out=out, name="fig_results.png",
    )
    return {
        "arnold_restored": bool(np.array_equal(dec_a, plain)),
        "logistic_restored": bool(np.array_equal(dec_l, plain)),
        "wrong_key_psnr": wrong_psnr,
    }


# ---------------------------------------------------------------------------
# 实验 2：直方图与相邻像素相关性
# ---------------------------------------------------------------------------
def exp_statistics(images, out):
    rows = []
    for label, (plain, enc_a, enc_l) in images.items():
        for kind, arr in (("原图", plain), ("Arnold 密文", enc_a), ("Logistic 密文", enc_l)):
            rows.append({"image": label, "kind": kind, "entropy": entropy(arr), **corr_values(arr)})
    plain, cipher_a, cipher_l = images["astronaut"]

    # 直方图：R、G、B 三个通道。纵轴取对数，否则原图在 0 处的尖峰会把其余部分压扁
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.5), constrained_layout=True)
    for ax, arr, title in zip(axes, (plain, cipher_a, cipher_l), ("(a) 原图", "(b) Arnold 密文", "(c) Logistic 密文")):
        for channel, color, name in zip(range(3), ("#d62728", "#2ca02c", "#1f77b4"), ("R", "G", "B")):
            ax.plot(np.bincount(arr[..., channel].reshape(-1), minlength=256), color=color, lw=0.7, label=name)
        ax.set_yscale("log")
        ax.set_xlim(0, 255)
        ax.set_ylim(5e2, 1e5)
        ax.set_xlabel("像素值")
        ax.set_title(title)
    axes[0].set_ylabel("像素数（对数坐标）")
    axes[0].legend(loc="upper right", frameon=False, ncol=3, handlelength=1.2, columnspacing=0.8)
    save(fig, out, "fig_histogram.png")

    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 6.0), constrained_layout=True)
    for row, (arr, name) in enumerate(((plain, "原图"), (cipher_a, "Arnold 密文"), (cipher_l, "Logistic 密文"))):
        for col, (label, direction) in enumerate(DIRECTIONS):
            x, y = adjacent_pairs(arr, direction)
            axes[row, col].scatter(x, y, s=2.5, alpha=0.35, linewidths=0, color="#1f4e9c")
            axes[row, col].set_xlim(-8, 263)
            axes[row, col].set_ylim(-8, 263)
            # 标题只写方向和相关系数，图像名称放在纵轴标签里，否则相邻两个小图的标题会叠在一起
            axes[row, col].set_title(f"{label}方向  r = {correlation(arr, direction):+.4f}")
            axes[row, col].set_ylabel(f"{name}\n像素值")
            axes[row, col].set_xlabel("相邻像素值")
    save(fig, out, "fig_correlation.png")
    return rows


# ---------------------------------------------------------------------------
# 实验 3：差分攻击（NPCR / UACI）
# ---------------------------------------------------------------------------
def exp_differential(plain, enc_a, enc_l, out):
    changed = plain.copy()
    changed[CHANGED_PIXEL] ^= 1  # 把该像素的 R、G、B 各改动 1 个灰度级
    diff_a = ArnoldCipher(KEY_ARNOLD).encrypt(changed)
    diff_l = LogisticCipher(KEY_LOGISTIC).encrypt(changed)
    candidates = (
        ("Arnold 置乱加密", enc_a, diff_a),
        ("Logistic，无反馈线性链（对照）", linear_chain_encrypt(plain, KEY_LOGISTIC), linear_chain_encrypt(changed, KEY_LOGISTIC)),
        ("Logistic 置乱-扩散加密", enc_l, diff_l),
    )
    rows = [{"algorithm": label, "npcr": npcr(before, after), "uaci": uaci(before, after),
             "changed_bytes": int(np.count_nonzero(before != after))} for label, before, after in candidates]

    # Arnold 的密文只有 3 个字节各变化 1，差值图看上去是全黑的，所以用红圈标出它们的位置
    changed_cipher_pixels = [tuple(p) for p in np.argwhere(np.any(enc_a != diff_a, axis=-1))]
    y, x = CHANGED_PIXEL
    image_grid(
        [plain, changed, np.abs(enc_a.astype(int) - diff_a.astype(int)).astype(np.uint8),
         np.abs(enc_l.astype(int) - diff_l.astype(int)).astype(np.uint8)],
        ["(a) 原图 P", f"(b) 改动 1 个像素后的 P′\n（坐标 x = {x}, y = {y}，红圈处）",
         "(c) Arnold 密文的差值 |C_A − C_A′|\n（只有红圈处的 3 个字节各变化 1）", "(d) Logistic 密文的差值 |C_L − C_L′|"],
        ncols=2, out=out, name="fig_differential.png",
        marks={1: [(y, x)], 2: changed_cipher_pixels},
    )
    return rows


# ---------------------------------------------------------------------------
# 实验 4：穷举攻击
# ---------------------------------------------------------------------------
def exp_bruteforce(plain, enc_a, enc_l, out):
    result = bruteforce_arnold(enc_a)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7), constrained_layout=True)
    ax.plot(np.arange(1, result["period"]), result["curve"], lw=0.9, color="#1f4e9c")
    ax.axvline(result["trials"], color="#d62728", ls="--", lw=0.9)
    ax.annotate(f"k = {result['trials']}：得分最高，恢复出原图，n = T − k = {result['key']}",
                xy=(result["trials"], result["curve"].max()), xytext=(30, 2.75),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#d62728"), color="#d62728", fontsize=10)
    ax.set_xlabel(f"对密文连续做 k 次猫映射（k = 1, 2, …, T − 1 = {result['period'] - 1}）")
    ax.set_ylabel("得分（三个方向相邻像素\n相关系数之和）")
    ax.set_ylim(-0.5, 3.3)
    ax.set_xlim(0, result["period"])
    save(fig, out, "fig_bruteforce.png")

    # Logistic 的密钥空间为 2^128，无法真的穷举，只能用单次尝试的耗时估算代价
    cipher = LogisticCipher("%032x" % (int(KEY_LOGISTIC, 16) ^ (1 << 100)))
    cost = []
    for _ in range(5):
        start = time.perf_counter()
        cipher.decrypt(enc_l)
        cost.append(time.perf_counter() - start)
    per_trial = float(np.median(cost))
    return {
        "period": result["period"], "key": result["key"], "trials": result["trials"],
        "full_scan_seconds": result["seconds"], "recovered_exact": bool(np.array_equal(result["recovered"], plain)),
        "logistic_seconds_per_trial": per_trial,
        "logistic_expected_years": bruteforce_cost(per_trial, 2 ** KEY_BITS),
        "cat_map_periods": {str(n): arnold_period(n) for n in (64, 128, 256, 512, 1024)},
    }


# ---------------------------------------------------------------------------
# 实验 5：选择明文攻击
# ---------------------------------------------------------------------------
def exp_chosen_plaintext(plain, enc_a, enc_l, out):
    start = time.perf_counter()
    permutation = chosen_plaintext_attack(ArnoldCipher(KEY_ARNOLD).encrypt, plain.shape)  # 攻击者只能调用加密函数
    seconds_a = time.perf_counter() - start
    recovered = permutation_decrypt(enc_a, permutation)

    start = time.perf_counter()
    labels = chosen_plaintext_attack(LogisticCipher(KEY_LOGISTIC).encrypt, plain.shape)
    seconds_l = time.perf_counter() - start
    try:
        permutation_decrypt(enc_l, labels)
        logistic_failed = False
    except ValueError:  # 读出的编号越界或有重复，根本构不成置换表
        logistic_failed = True

    # 取编号的第 8 位（从 0 数起）作示意：它的周期 512 字节正好整除一行 1536 字节，图案是规整的竖条纹
    probe = (((np.arange(plain.size) >> 8) & 1).astype(np.uint8) * 255).reshape(plain.shape)
    zero = np.zeros_like(plain)
    image_grid(
        [probe, ArnoldCipher(KEY_ARNOLD).encrypt(probe), recovered,
         probe, LogisticCipher(KEY_LOGISTIC).encrypt(probe), None],
        ["(a) 选择明文（编号的第 9 位）", "(b) 其 Arnold 密文", "(c) 恢复置换表后解密目标密文",
         "(d) 同一张选择明文", "(e) 其 Logistic 密文", None],
        ncols=3, out=out, name="fig_chosen_plaintext.png",
        notes={5: f"(f) 同样的攻击对 Logistic 失败：\n读出的编号不构成置换表\n（耗时 {seconds_l:.2f} s）"},
    )
    return {
        "n_images": (plain.size - 1).bit_length(), "arnold_seconds": seconds_a, "logistic_seconds": seconds_l,
        "arnold_recovered_exact": bool(np.array_equal(recovered, plain)), "logistic_attack_failed": logistic_failed,
        "zero_image_entropy": {"arnold": entropy(ArnoldCipher(KEY_ARNOLD).encrypt(zero)),
                               "logistic": entropy(LogisticCipher(KEY_LOGISTIC).encrypt(zero))},
    }


# ---------------------------------------------------------------------------
# 实验 6：裁剪与噪声攻击（鲁棒性）
# ---------------------------------------------------------------------------
def exp_robustness(plain, enc_a, enc_l, out):
    panels, titles, rows = [], [], []
    for label, tamper, caption in (("裁剪 1/16", crop_attack, "密文被裁剪 1/16 后解密"),
                                   ("1% 椒盐噪声", noise_attack, "密文被加入 1% 椒盐噪声后解密")):
        for name, cipher, enc in (("Arnold", ArnoldCipher(KEY_ARNOLD), enc_a),
                                  ("Logistic", LogisticCipher(KEY_LOGISTIC), enc_l)):
            recovered = cipher.decrypt(tamper(enc))
            value = psnr(plain, recovered)
            rows.append({"attack": label, "algorithm": name, "psnr": value})
            panels.append(recovered)
            titles.append(f"{caption}\n{name}，PSNR = {value:.2f} dB")
    image_grid(panels, titles, ncols=2, out=out, name="fig_robustness.png")
    return rows


# ---------------------------------------------------------------------------
# 实验 7：密钥敏感性
# ---------------------------------------------------------------------------
def exp_key_sensitivity(plain, enc_a, enc_l, out):
    """用"差一点"的密钥去解密，看结果与原图相差多少（PSNR 越低越敏感）。"""
    rows = []
    key = int(KEY_LOGISTIC, 16)
    # 128bit 密钥的 4 个字各改动 1 位：w1 占第 127~96 位，w2 占第 95~64 位，依此类推
    for name, bit in (("w1 最高位", 127), ("w1 最低位", 96), ("w2 最低位", 64),
                      ("w3 最低位", 32), ("w4 最高位", 31), ("w4 最低位", 0)):
        wrong = LogisticCipher("%032x" % (key ^ (1 << bit))).decrypt(enc_l)
        rows.append({"algorithm": "Logistic", "change": f"密钥第 {bit + 1} 位取反（{name}）",
                     "psnr": psnr(plain, wrong), "corr": correlation(wrong)})
    for wrong_key in (KEY_ARNOLD - 1, KEY_ARNOLD + 1):  # Arnold 的密钥是整数，只能 ±1
        wrong = ArnoldCipher(wrong_key).decrypt(enc_a)
        rows.append({"algorithm": "Arnold", "change": f"迭代次数改为 n = {wrong_key}",
                     "psnr": psnr(plain, wrong), "corr": correlation(wrong)})
    return rows


# ---------------------------------------------------------------------------
# 实验 8：加解密耗时
# ---------------------------------------------------------------------------
def exp_timing(source, out):
    rows = []
    for size, repeats in ((128, 20), (256, 10), (512, 7), (1024, 5)):
        image = load_image(source, size)
        for name, cipher in (("Arnold", ArnoldCipher(KEY_ARNOLD)), ("Logistic", LogisticCipher(KEY_LOGISTIC))):
            encrypted = cipher.encrypt(image)
            for operation, run, arr in (("加密", cipher.encrypt, image), ("解密", cipher.decrypt, encrypted)):
                cost = []
                for _ in range(repeats):
                    start = time.perf_counter()
                    run(arr)
                    cost.append(time.perf_counter() - start)
                rows.append({"size": size, "algorithm": name, "operation": operation, "repeats": repeats,
                             "median_ms": float(np.median(cost)) * 1000, "mean_ms": float(np.mean(cost)) * 1000})

    sizes = (128, 256, 512, 1024)
    lookup = {(r["size"], r["algorithm"], r["operation"]): r["median_ms"] for r in rows}
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8), constrained_layout=True)
    for name, operation, color, marker in (("Arnold", "加密", "#8fb8de", "o"), ("Arnold", "解密", "#2f6db5", "o"),
                                           ("Logistic", "加密", "#f2b19a", "s"), ("Logistic", "解密", "#d6552a", "s")):
        ax.plot(sizes, [lookup[(s, name, operation)] for s in sizes], marker=marker, ms=4, lw=1.2, color=color,
                label=f"{name} {operation}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes, [f"{s}×{s}" for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("图像尺寸")
    ax.set_ylabel("耗时 / ms（对数坐标）")
    ax.grid(axis="y", which="major", color="#dddddd", lw=0.6)
    ax.legend(frameon=False, ncol=2)
    save(fig, out, "fig_timing.png")
    return rows


def main():
    parser = argparse.ArgumentParser(description="一键复现报告中的全部实验")
    parser.add_argument("--only", nargs="*", default=[], help="只运行名称包含这些关键字的实验")
    parser.add_argument("--output", default=os.path.join(HERE, "output"))
    args = parser.parse_args()
    out = args.output
    os.makedirs(out, exist_ok=True)
    setup_style()

    plain = load_image(os.path.join(HERE, "data", "astronaut.png"))
    plain2 = load_image(os.path.join(HERE, "data", "chelsea.png"), 256)
    enc_a = ArnoldCipher(KEY_ARNOLD).encrypt(plain)
    enc_l = LogisticCipher(KEY_LOGISTIC).encrypt(plain)
    images = {
        "astronaut": (plain, enc_a, enc_l),
        "chelsea": (plain2, ArnoldCipher(KEY_ARNOLD).encrypt(plain2), LogisticCipher(KEY_LOGISTIC).encrypt(plain2)),
    }
    experiments = {
        "roundtrip": lambda: exp_roundtrip(plain, enc_a, enc_l, out),
        "statistics": lambda: exp_statistics(images, out),
        "differential": lambda: exp_differential(plain, enc_a, enc_l, out),
        "bruteforce": lambda: exp_bruteforce(plain, enc_a, enc_l, out),
        "chosen_plaintext": lambda: exp_chosen_plaintext(plain, enc_a, enc_l, out),
        "robustness": lambda: exp_robustness(plain, enc_a, enc_l, out),
        "key_sensitivity": lambda: exp_key_sensitivity(plain, enc_a, enc_l, out),
        "timing": lambda: exp_timing(os.path.join(HERE, "data", "astronaut.png"), out),
    }

    metrics = {"environment": {"platform": platform.platform(), "python": platform.python_version(),
                               "numpy": np.__version__, "matplotlib": mpl.__version__}}
    for name, run in experiments.items():
        if args.only and not any(key in name for key in args.only):
            continue
        print(f"[{name}]")
        metrics[name] = run()
    filename = "metrics.json" if not args.only else "metrics_partial.json"
    with open(os.path.join(out, filename), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print(f"数值指标已写入 {os.path.relpath(os.path.join(out, filename), HERE)}")


if __name__ == "__main__":
    main()
