# 混沌图像加密算法设计与实现 —— 代码说明

对应《网络空间安全概论》结题报告（主题：图像安全）。同一主题下实现了两种图像加密算法，每种都包含加密和解密：

- **算法一**：基于 Arnold 猫映射的置乱加密（`imgcipher/arnold.py`）
- **算法二**：基于 Logistic 混沌映射的置乱-扩散加密（`imgcipher/logistic.py`）

另外实现了评估指标（`imgcipher/metrics.py`）、四种攻击（`imgcipher/attacks.py`）、命令行工具（`main.py`）、自测脚本（`tests/`）和一键复现报告全部图表的脚本（`run_experiments.py`、`draw_diagrams.py`）。

## 1. 运行环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Windows / Linux / macOS 均可（报告中的数据在 64 位 Windows 11 上得到） |
| Python | 建议 3.10 及以上（在 3.12.16 和 3.13.9 上测试通过） |
| 依赖库 | `numpy >= 1.24`、`Pillow >= 9.0`、`matplotlib >= 3.6` |

安装依赖：

```bash
pip install -r requirements.txt
```

报告中的实验数据对应的版本是 Python 3.12.16、NumPy 2.5.4、Pillow 13.0.0、Matplotlib 3.11.2，处理器为 Intel Core i9-12900H。**耗时会随机器不同而变化**，其余指标只取决于算法本身。

## 2. 目录结构

```
code/
├── main.py               命令行入口：keygen / encrypt / decrypt / eval
├── imgcipher/            算法实现
│   ├── arnold.py         算法一：Arnold 猫映射置乱加密
│   ├── logistic.py       算法二：Logistic 混沌置乱-扩散加密
│   ├── metrics.py        评估指标：信息熵、相邻像素相关性、NPCR、UACI、PSNR
│   ├── attacks.py        攻击：穷举、选择明文、裁剪、噪声
│   └── utils.py          图像读写、密钥生成
├── tests/run_tests.py    自测脚本（9 项测试，不需要 pytest）
├── run_experiments.py    一键复现报告中的全部实验图和数据
├── draw_diagrams.py      绘制报告中的原理图和流程图
├── requirements.txt
├── data/                 测试样例图像
│   ├── astronaut.png     512×512 彩色图
│   └── chelsea.png       451×300 彩色图（非正方形）
└── output/               运行结果（运行上面的脚本会重新生成）
    ├── figures/          报告中使用的 12 幅图（PNG，300 dpi）
    ├── images/           加密图、解密图等示例图像
    └── metrics.json      全部数值指标
```

## 3. 密钥与输入输出

| 算法 | `--alg` | 密钥 `--key` | 输入 | 输出 |
| --- | --- | --- | --- | --- |
| 算法一 | `arnold` | 迭代次数 `n`，整数，`1 ≤ n ≤ T−1`（T 是猫映射在 N×N 图像上的周期，512×512 时 T = 384） | 任意彩色图像；非正方形时取中心的最大正方形区域 | 与输入正方形同尺寸的密文图像 |
| 算法二 | `logistic` | 128 bit 密钥，写成 32 位十六进制字符串 | 任意尺寸的彩色图像 | 同尺寸的密文图像 |

图像统一按 RGB 三通道处理，灰度图会复制成三个通道。读入的图像一律转成 uint8 数组，每个通道一个字节。

**密文图像必须保存为 PNG、BMP 等无损格式。** 保存成 JPG 会引入量化误差，解密时无法恢复原图。

## 4. 命令行用法

以下命令都在 `code/` 目录下运行。

### 4.1 生成随机密钥

```bash
python main.py keygen --alg arnold --size 512    # 输出一个 1~383 之间的整数
python main.py keygen --alg logistic             # 输出一个 32 位十六进制字符串
```

`--size` 是图像边长，Arnold 算法的密钥范围与它有关，默认 512。

### 4.2 加密与解密

```bash
# 算法一
python main.py encrypt --alg arnold   --key 5 --input data/astronaut.png --output enc_arnold.png
python main.py decrypt --alg arnold   --key 5 --input enc_arnold.png   --output dec_arnold.png

# 算法二
python main.py encrypt --alg logistic --key 5be2c07a9f14d3638a0e6b7d21cf4a58 --input data/astronaut.png --output enc_logistic.png
python main.py decrypt --alg logistic --key 5be2c07a9f14d3638a0e6b7d21cf4a58 --input enc_logistic.png --output dec_logistic.png
```

| 参数 | 含义 |
| --- | --- |
| `--alg` | `arnold`（算法一）或 `logistic`（算法二） |
| `--key` | 算法一填迭代次数 n；算法二填 32 位十六进制字符串（大小写均可） |
| `--input` | 输入图像路径 |
| `--output` | 输出图像路径，请用 `.png` |

每条命令会输出结果图像的尺寸和像素数据的 SHA-256，方便核对两次运行的结果是否逐字节一致。例如：

```
> python main.py encrypt --alg arnold --key 5 --input data/astronaut.png --output enc_arnold.png
加密完成：enc_arnold.png  尺寸 512x512
像素数据 SHA-256：f6dfe8a146671902f04b2d967f4d1ad952cea7ce1edd5b031abb6327588d8a72
```

密钥不合法时会报错并说明原因：

```
ValueError: 密钥 n=500 超出范围：512×512 图像上猫映射的周期 T=384，n 应取 1~383 之间的整数
ValueError: Logistic 算法的密钥应为 32 位十六进制字符串（128bit）
```

### 4.3 计算评估指标

```bash
python main.py eval --original data/astronaut.png --encrypted enc_logistic.png --decrypted dec_logistic.png
```

| 参数 | 含义 |
| --- | --- |
| `--original` | 原始明文图像（必填） |
| `--encrypted` | 待评估的密文图像（必填），计算信息熵和三个方向的相邻像素相关性 |
| `--encrypted2` | 可选。另一幅密文，给出时计算 NPCR 和 UACI |
| `--decrypted` | 可选。解密结果，给出时计算它相对原图的 PSNR |

输出是 JSON，例如：

```json
{
  "熵/bit": 7.9998,
  "相邻像素相关性": {
    "水平": -0.0188,
    "垂直": -0.0024,
    "对角": -0.0193
  },
  "解密图相对原图的PSNR/dB": "inf（逐像素完全一致）"
}
```

### 4.4 在 Python 中调用

```python
from imgcipher import ArnoldCipher, LogisticCipher
from imgcipher.utils import load_image, save_image

plain = load_image("data/astronaut.png")                  # uint8 数组，形状 (512, 512, 3)
cipher = LogisticCipher("5be2c07a9f14d3638a0e6b7d21cf4a58")
encrypted = cipher.encrypt(plain)
decrypted = cipher.decrypt(encrypted)                     # 与 plain 逐字节相同
save_image(encrypted, "enc.png")

arnold = ArnoldCipher(5)                                  # 密钥是迭代次数 n
assert (arnold.decrypt(arnold.encrypt(plain)) == plain).all()
```

## 5. 测试样例与预期结果

### 5.1 样例图像

两幅图像都取自 scikit-image 的示例数据集，许可见 scikit-image 文档。

| 文件 | 尺寸 | 文件的 SHA-256 |
| --- | --- | --- |
| `data/astronaut.png` | 512×512 | `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5` |
| `data/chelsea.png` | 451×300 | `596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb` |

### 5.2 加解密结果

下表是各命令输出图像的**像素数据**的 SHA-256（即命令行打印的值，可用 `imgcipher.utils.image_digest` 计算）。算法二的密钥均为 `5be2c07a9f14d3638a0e6b7d21cf4a58`。

| 输入 | 命令 | 输出尺寸 | 像素数据的 SHA-256 |
| --- | --- | --- | --- |
| `astronaut.png` | `encrypt --alg arnold --key 5` | 512×512 | `f6dfe8a146671902f04b2d967f4d1ad952cea7ce1edd5b031abb6327588d8a72` |
| `astronaut.png` | `encrypt --alg logistic` | 512×512 | `982a2d69bc6fd000d60433e4665301dbd308fcf2308c252d047618d2b9286b83` |
| 上述任一密文 | 对应的 `decrypt` 命令 | 512×512 | `a8c429c18afa7b0fd5673e598d73a21225d94c864a71bbb3885126fdecb41071`（与原图相同） |
| `chelsea.png` | `encrypt --alg arnold --key 5` | 300×300（取中心正方形） | `bcb536e4c18d2815b9a5b6c323c0816e05a93af22f688e8870544d31fc0d7f29` |
| `chelsea.png` | `encrypt --alg logistic` | 451×300 | `f75ded366882aca5ebeacc83d105d443e203e09003ab05aa988d1ce086a58f62` |

这些值在 Python 3.12/NumPy 2.5 和 Python 3.13/NumPy 2.3 两个环境下相同。解密结果与原图逐字节一致，PSNR 为无穷大。

### 5.3 预期指标

对 `astronaut.png`：

| 指标 | 原图 | 算法一密文（n = 5） | 算法二密文 |
| --- | --- | --- | --- |
| 信息熵 / bit | 7.4718 | 7.4718 | 7.9998 |
| 相邻像素相关性（水平） | +0.9818 | +0.0755 | −0.0188 |
| 相邻像素相关性（垂直） | +0.9841 | +0.2006 | −0.0024 |
| 相邻像素相关性（对角） | +0.9720 | +0.2723 | −0.0193 |
| 改动 1 个像素后的 NPCR | — | ≈ 0 | 99.62% |
| 改动 1 个像素后的 UACI | — | ≈ 0 | 33.49% |
| 用错误密钥解密的 PSNR | — | 7.00 dB（n = 4） | 6.92~7.26 dB |

算法二的穷举攻击和选择明文攻击实验结果（`run_experiments.py` 的输出）：

- 算法一：512×512 图像的周期 T = 384，穷举在第 379 次尝试时恢复原图；
- 算法二：密钥空间为 2^128，按单次解密的耗时估算，穷举约需 10^30 年量级；选择明文攻击失败。

完整数据见 `output/metrics.json`。

## 6. 自测

```bash
python tests/run_tests.py
```

不需要安装 pytest（安装了的话也可以直接运行 `pytest`）。共 9 项测试，全部通过时每项输出一行"通过"，退出码为 0：

| 测试 | 检查内容 |
| --- | --- |
| `test_arnold_period` | 猫映射周期的计算是否正确 |
| `test_arnold_roundtrip` | 算法一加密后能逐字节解密 |
| `test_arnold_rejects_key_out_of_range` | 密钥 n 超出周期范围时报错 |
| `test_logistic_roundtrip` | 算法二加密后能逐字节解密 |
| `test_logistic_non_square_image` | 算法二对 451×300 的非正方形图像同样正确（最后一个分组不满 1024 字节） |
| `test_logistic_wrong_key_fails` | 改动密钥中的 5 个比特（涉及全部 4 个密钥字）后，解密结果与原图的 PSNR 都低于 12 dB |
| `test_logistic_statistics` | 密文信息熵高于 7.99，NPCR 高于 99%、UACI 高于 33% |
| `test_chosen_plaintext_attack_breaks_arnold` | 不知道密钥时，用选择明文攻击恢复出算法一的原图 |
| `test_bruteforce_breaks_arnold` | 穷举攻击恢复出算法一的密钥和原图 |

## 7. 复现报告中的图表

```bash
python run_experiments.py       # 约 1~2 分钟，输出到 output/
python draw_diagrams.py         # 几秒钟，输出到 output/figures/
```

`run_experiments.py` 会重新生成 `output/figures/`、`output/images/` 和 `output/metrics.json`。只想跑其中几个实验时用 `--only`，例如 `python run_experiments.py --only timing attack`，这时数据写到 `metrics_partial.json`，不覆盖完整结果。耗时实验受机器负载影响很大，应当在机器空闲时运行。

| 文件（`output/figures/`） | 报告中 | 内容 |
| --- | --- | --- |
| `fig_diagram_arnold.png` | 图 2.1 | Arnold 猫映射原理图（自绘） |
| `fig_diagram_logistic.png` | 图 2.2 | Logistic 映射分岔图与算法二总体设计（自绘） |
| `fig_flow_arnold.png` | 图 3.1 | 算法一加解密流程图（自绘） |
| `fig_flow_logistic.png` | 图 3.2 | 算法二加解密流程图（自绘） |
| `fig_results.png` | 图 3.3 | 加解密结果 |
| `fig_histogram.png` | 图 3.4 | 直方图 |
| `fig_correlation.png` | 图 3.5 | 相邻像素相关性分布 |
| `fig_differential.png` | 图 3.6 | 差分攻击 |
| `fig_bruteforce.png` | 图 3.7 | 穷举攻击 |
| `fig_chosen_plaintext.png` | 图 3.8 | 选择明文攻击 |
| `fig_robustness.png` | 图 3.9 | 裁剪与噪声攻击 |
| `fig_timing.png` | 图 3.10 | 加解密耗时 |

绘图使用 Times New Roman 和黑体（SimHei），没有这两款字体时 matplotlib 会依次尝试微软雅黑和 DejaVu Sans；系统里没有任何中文字体时，图中的中文会显示成方框。

## 8. 说明

- 算法一（仅置乱）在原理上就是不安全的，报告里用它来演示密钥空间过小、直方图泄漏和各类攻击的效果，请不要用于任何需要保密的场合。
- 算法二是按"置乱—扩散"结构设计的教学用算法，只做了统计分析，没有经过专业的密码分析；它也不提供完整性保护，密文被篡改后无法察觉。实际应用请使用 AES 等标准算法。
