"""绘制报告中的原理图、设计图和流程图（全部由本脚本用 matplotlib 绘制）。

用法：
    python draw_diagrams.py

输出（output/figures/）：
    fig_diagram_arnold.png    Arnold 猫映射原理图
    fig_diagram_logistic.png  Logistic 映射原理图与算法二总体设计图
    fig_flow_arnold.png       算法一（Arnold）流程图
    fig_flow_logistic.png     算法二（Logistic）流程图
"""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from imgcipher import ArnoldCipher  # noqa: E402
from imgcipher.logistic import BLOCK, CHAIN, MU, N0  # noqa: E402
from imgcipher.utils import load_image  # noqa: E402

OUT = os.path.join(HERE, "output", "figures")
WIDTH = 6.4  # 图宽（英寸），与报告版心宽度相当
ARROW = "#4a4a4a"
LABEL = "#b34700"
STYLE = {  # 三类框的填充色与边框色
    "process": ("#eaf2fb", "#2f6db5"),
    "decision": ("#fdf3e7", "#d9822b"),
    "terminal": ("#eaf6ec", "#3a8f4a"),
}


def setup_style():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimHei", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
        "savefig.dpi": 300,
    })


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  已生成 {os.path.relpath(path, HERE)}")


class Canvas:
    """在以"单位坐标"作画的画布上绘制流程图/框图。

    注意：文字里不要把中文和 $...$ 公式写进同一段，matplotlib 会把整段文字按公式字体渲染。
    """

    def __init__(self, width, height, bottom=0, rect=None):
        if rect is None:  # 独占一张图
            self.fig = plt.figure(figsize=(WIDTH, WIDTH * (height - bottom) / width))
            self.ax = self.fig.add_axes([0, 0, 1, 1])
        else:             # 作为已有 figure 中的一个子图
            self.ax = rect
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(bottom, height)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

    def node(self, x, y, w, h, text, kind="process", size=10):
        """以 (x, y) 为中心画一个框并写入文字。kind 取 process / decision / terminal。"""
        face, edge = STYLE[kind]
        if kind == "decision":
            patch = Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], closed=True)
        elif kind == "terminal":
            patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}")
        else:
            patch = Rectangle((x - w / 2, y - h / 2), w, h)
        patch.set_facecolor(face)
        patch.set_edgecolor(edge)
        patch.set_linewidth(1.1)
        self.ax.add_patch(patch)
        self.ax.text(x, y, text, ha="center", va="center", fontsize=size, linespacing=1.35)

    def arrow(self, points, label=None, label_at=None):
        """沿折线 points 画箭头（最后一段带箭头）。label 写在 label_at 处。"""
        xs, ys = zip(*points)
        if len(points) > 2:
            self.ax.plot(xs[:-1], ys[:-1], color=ARROW, lw=1.0, solid_capstyle="round")
        self.ax.annotate("", xy=points[-1], xytext=points[-2],
                         arrowprops=dict(arrowstyle="-|>", mutation_scale=11, lw=1.0, color=ARROW,
                                         shrinkA=0, shrinkB=0))
        if label:
            self.ax.text(*label_at, label, ha="center", va="center", fontsize=9.5, color=LABEL)

    def note(self, x, y, text, size=9, color="#222222"):
        self.ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, linespacing=1.55)

    def save(self, name):
        save(self.fig, name)


# ---------------------------------------------------------------------------
# 图 1：Arnold 猫映射原理图
# ---------------------------------------------------------------------------
def diagram_arnold():
    plain = load_image(os.path.join(HERE, "data", "astronaut.png"), size=128)
    n = plain.shape[0]
    v, u = np.mgrid[0:3 * n, 0:2 * n]  # v 为行号（纵坐标 y'），u 为列号（横坐标 x'），画布宽 2N、高 3N
    x, y = 2 * u - v, -u + v          # 用逆矩阵 A⁻¹ = [[2, -1], [-1, 1]] 反查它来自原图的哪个像素
    inside = (x >= 0) & (x < n) & (y >= 0) & (y < n)
    stretched = np.full((3 * n, 2 * n, 3), 232, np.uint8)  # 落在原方阵之外的部分画成浅灰
    stretched[inside] = plain[y[inside], x[inside]]
    stretched = stretched[::-1]  # 翻转行，使 y' 轴向上，与数学坐标一致

    fig = plt.figure(figsize=(WIDTH, 3.5))
    ax = fig.add_axes([0, 0.27, 1, 0.73])
    ax.set_xlim(-0.3, 12.6)
    ax.set_ylim(-1.05, 4.5)
    ax.set_aspect("equal")
    ax.axis("off")
    height = 4.0
    left_b = 5.5  # 中间画布的左边界，宽 8/3，高 4（对应 2N × 3N）
    panels = [(0.0, 4.0, plain, "(a) 原图 P（N×N）"),
              (left_b, left_b + 8 / 3, stretched, "(b) 线性变换后\n（超出 N×N 的部分待折叠）"),
              (9.6, 13.6, ArnoldCipher(1).encrypt(plain), "(c) 对 N 取模，折叠回 N×N")]
    for x0, x1, image, caption in panels:
        ax.imshow(image, extent=(x0, x1, 0.0, height), interpolation="nearest")
        ax.text((x0 + x1) / 2, -0.62, caption, ha="center", va="center", fontsize=9.5, linespacing=1.3)
    # 折叠时的剪切线：x' = N 一条竖线，y' = N、2N 两条横线
    ax.plot([left_b + 4 / 3] * 2, [0, height], color="#d62728", lw=0.8, ls="--")
    for cut in (n, 2 * n):
        ax.plot([left_b, left_b + 8 / 3], [cut / n * height / 3] * 2, color="#d62728", lw=0.8, ls="--")
    ax.annotate("", xy=(left_b - 0.12, 2.0), xytext=(4.15, 2.0),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=12, lw=1.1, color=ARROW))
    ax.text(4.77, 2.32, "乘矩阵 A", ha="center", fontsize=9.5)
    ax.annotate("", xy=(9.45, 2.0), xytext=(left_b + 8 / 3 + 0.12, 2.0),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=12, lw=1.1, color=ARROW))
    ax.text(8.95, 2.32, "mod N", ha="center", fontsize=9.5)

    fig.text(0.5, 0.145, "x′ = (x + y) mod N,      y′ = (x + 2y) mod N", ha="center", fontsize=13)
    fig.text(0.5, 0.03, "矩阵行列式为 1，所以它是 N² 个位置上的一一对应；把 (a)→(c) 的过程重复 n 次即得密文，n 为密钥",
             ha="center", fontsize=9, color="#333333")
    save(fig, "fig_diagram_arnold.png")


# ---------------------------------------------------------------------------
# 图 2：Logistic 映射原理图与算法二总体设计图
# ---------------------------------------------------------------------------
def bifurcation(ax):
    """Logistic 映射的分岔图：横轴为参数 μ，纵轴为丢掉过渡段之后的迭代取值。"""
    mus = np.linspace(2.5, 4.0, 500)
    xs, ys = [], []
    for mu in mus:
        x = 0.3
        for _ in range(400):  # 先迭代一段时间，让轨道落到吸引子上
            x = mu * x * (1.0 - x)
        orbit = []
        for _ in range(300):
            x = mu * x * (1.0 - x)
            orbit.append(x)
        xs.append(np.full(300, mu))
        ys.append(orbit)
    ax.plot(np.concatenate(xs), np.concatenate(ys), ",", color="#1f4e9c", alpha=0.45)
    ax.axvspan(3.5699, 4.0, color="#d62728", alpha=0.05, lw=0)
    ax.axvline(MU, color="#d62728", ls="--", lw=0.9)
    ax.annotate(f"μ = {MU}\n（本文取值）", xy=(MU, 1.0), xytext=(MU - 0.05, 1.13), ha="right", va="center",
                fontsize=8.5, color="#d62728", linespacing=1.3,
                arrowprops=dict(arrowstyle="-", lw=0.7, color="#d62728", relpos=(0.85, 0.0)))
    ax.text(3.765, 0.045, "混沌区", ha="center", fontsize=9, color=LABEL)
    ax.text(3.22, 0.50, "倍周期分岔", ha="center", fontsize=9, color="#555555")
    ax.set_xlim(2.5, 4.02)
    ax.set_ylim(0, 1.24)
    ax.set_xlabel("参数 μ")
    ax.set_ylabel("迭代取值 x")
    ax.set_title("(a) Logistic 映射的分岔图", fontsize=10, loc="left")


def diagram_logistic():
    fig = plt.figure(figsize=(WIDTH, 3.5))
    ax1 = fig.add_axes([0.085, 0.115, 0.22, 0.80])
    bifurcation(ax1)
    ax1.tick_params(labelsize=8)
    ax2 = fig.add_axes([0.315, 0.0, 0.685, 1.0])
    ax2.set_title("(b) 置乱-扩散总体设计", fontsize=10, pad=3)
    c = Canvas(118, 100, rect=ax2)
    c.node(22, 93, 36, 8, "密钥 K（128 bit）")
    c.node(85, 93, 56, 10, "密钥扩展\n得到 4 个初值 x₀, y₀, z₀, t₀", size=9.5)
    c.arrow([(40, 93), (57, 93)])
    c.node(23, 68, 44, 14, "Logistic 迭代（初值 x₀）\n排序得到置乱表 π", size=9.5)
    c.node(85, 68, 56, 15, "Logistic 迭代（初值 y₀ 或 z₀）\n初值 + 链入字/2³² + 偏移 t_b\n得到各分组的密钥流", size=9.5)
    c.arrow([(64, 88), (64, 82.5), (23, 82.5), (23, 75)], "x₀", (43.5, 85))
    c.arrow([(92, 88), (92, 75.5)])
    c.node(10, 30, 18, 10, "明文 P")
    c.node(35, 30, 20, 10, "置乱\nQ = P[π]")
    c.node(61, 30, 20, 10, "前向扩散\n逐分组")
    c.node(87, 30, 20, 10, "后向扩散\n逐分组")
    c.node(109, 30, 16, 10, "密文 C")
    c.arrow([(19, 30), (25, 30)])
    c.arrow([(45, 30), (51, 30)])
    c.arrow([(71, 30), (77, 30)])
    c.arrow([(97, 30), (101, 30)])
    c.arrow([(23, 61), (23, 44), (35, 44), (35, 35)], "π", (23, 52))
    c.arrow([(58, 60.5), (58, 35)], "密钥流", (50.5, 47))
    c.arrow([(64, 35), (64, 60.5)])
    c.arrow([(83, 60.5), (83, 35)], "密钥流", (75.5, 47))
    c.arrow([(91, 35), (91, 60.5)], "链入字", (100, 47))
    c.note(65, 17.5, f"密文反馈：每个分组边界处的 {CHAIN} 个字节\n作为相邻分组的链入字，使密钥流随密文而变", size=9)
    c.note(65, 5.5, f"公开参数：μ = {MU}，每次丢弃前 {N0} 个值，\n每个分组 {BLOCK} 字节", size=8.5, color="#555555")
    save(fig, "fig_diagram_logistic.png")


# ---------------------------------------------------------------------------
# 图 3：算法一流程图
# ---------------------------------------------------------------------------
def flow_arnold():
    c = Canvas(140, 133, bottom=9)
    c.node(70, 126, 22, 7, "开始", "terminal")
    c.node(70, 115, 66, 8, "输入图像 P、密钥 n、运行模式")
    c.node(68, 101, 46, 13, "图像 P 是正方形吗？", "decision")
    c.node(117, 101, 42, 8, "截取中心的正方形区域")
    c.node(70, 85, 70, 8, "计算猫映射周期 T，校验 1 ≤ n < T")
    c.node(70, 70, 34, 12, "加密 / 解密？", "decision")
    c.node(34, 52, 60, 10, "加密：由 A 的 (T − n) 次幂\n（模 N）生成下标表 idx")
    c.node(106, 52, 60, 10, "解密：由 A 的 n 次幂\n（模 N）生成下标表 idx")
    c.node(70, 32, 76, 9, "按下标表 idx 重排像素，得到输出图像")
    c.node(70, 17, 22, 7, "结束", "terminal")
    c.arrow([(70, 122.5), (70, 119)])
    c.arrow([(70, 111), (70, 107.5)])
    c.arrow([(68, 94.5), (68, 89)], "是", (72, 92))
    c.arrow([(91, 101), (96, 101)], "否", (93.5, 103.5))
    c.arrow([(117, 97), (117, 85), (105.5, 85)])
    c.arrow([(53, 70), (34, 70), (34, 57)], "加密", (44, 72.5))
    c.arrow([(87, 70), (106, 70), (106, 57)], "解密", (96, 72.5))
    c.arrow([(34, 47), (34, 32), (31.5, 32)])
    c.arrow([(106, 47), (106, 32), (108.5, 32)])
    c.arrow([(70, 27.5), (70, 20.5)])
    c.save("fig_flow_arnold.png")


# ---------------------------------------------------------------------------
# 图 4：算法二流程图
# ---------------------------------------------------------------------------
def flow_logistic():
    c = Canvas(140, 156, bottom=18)
    c.node(70, 150, 22, 7, "开始", "terminal")
    c.node(70, 139, 72, 8, "输入图像 P、128bit 密钥 K、运行模式")
    c.node(70, 127, 70, 8, "密钥扩展：K → x₀, y₀, z₀, t₀")
    c.node(70, 115, 76, 8, "生成置乱表 π 和各分组的随机偏移")
    c.node(70, 100, 34, 12, "加密 / 解密？", "decision")
    c.node(34, 84, 54, 9, "置乱：Q = P[π]")
    c.node(34, 71, 60, 10, "前向扩散\n（逐分组，密文反馈）", size=9.5)
    c.node(34, 58, 60, 10, "后向扩散\n（逐分组，密文反馈）", size=9.5)
    c.node(106, 84, 52, 9, "后向逆扩散")
    c.node(106, 71, 52, 9, "前向逆扩散")
    c.node(106, 58, 52, 9, "逆置乱：P[π] = Q")
    c.node(70, 39, 34, 8, "输出图像")
    c.node(70, 25, 22, 7, "结束", "terminal")
    c.arrow([(70, 146.5), (70, 143)])
    c.arrow([(70, 135), (70, 131)])
    c.arrow([(70, 123), (70, 119)])
    c.arrow([(70, 111), (70, 106)])
    c.arrow([(53, 100), (34, 100), (34, 88.5)], "加密", (44, 102.5))
    c.arrow([(87, 100), (106, 100), (106, 88.5)], "解密", (96, 102.5))
    c.arrow([(34, 79.5), (34, 76)])
    c.arrow([(34, 66), (34, 63)])
    c.arrow([(106, 79.5), (106, 75.5)])
    c.arrow([(106, 66.5), (106, 62.5)])
    c.arrow([(34, 53), (34, 39), (52.5, 39)])
    c.arrow([(106, 53), (106, 39), (87.5, 39)])
    c.arrow([(70, 35), (70, 28.5)])
    c.save("fig_flow_logistic.png")


if __name__ == "__main__":
    setup_style()
    print("[draw_diagrams]")
    for drawer in (diagram_arnold, diagram_logistic, flow_arnold, flow_logistic):
        drawer()
