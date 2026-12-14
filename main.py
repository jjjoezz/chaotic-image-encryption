"""命令行入口：密钥生成 / 图像加密 / 图像解密 / 指标评估。

用法示例（在 code 目录下运行）：
    python main.py keygen --alg logistic
    python main.py encrypt --alg arnold   --key 5 --input data/astronaut.png --output enc.png
    python main.py decrypt --alg arnold   --key 5 --input enc.png --output dec.png
    python main.py eval --original data/astronaut.png --encrypted enc.png --decrypted dec.png

加密图请保存为 PNG 等无损格式；保存成 JPG 会引入量化误差，导致无法正确解密。
"""
import argparse
import json

from imgcipher import ArnoldCipher, LogisticCipher
from imgcipher.metrics import correlation, entropy, npcr, psnr, uaci
from imgcipher.utils import image_digest, load_image, random_key, save_image

CIPHERS = {"arnold": ArnoldCipher, "logistic": LogisticCipher}


def build_parser():
    parser = argparse.ArgumentParser(description="基于混沌映射的图像加密（Arnold 猫映射 / Logistic 映射）")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("keygen", help="生成一个随机密钥")
    p.add_argument("--alg", choices=CIPHERS, required=True, help="算法名称")
    p.add_argument("--size", type=int, default=512, help="图像边长（Arnold 的密钥范围与边长有关）")

    for name in ("encrypt", "decrypt"):
        p = sub.add_parser(name, help="图像加密" if name == "encrypt" else "图像解密")
        p.add_argument("--alg", choices=CIPHERS, required=True, help="算法名称")
        p.add_argument("--key", required=True, help="Arnold：迭代次数 n；Logistic：32 位十六进制字符串")
        p.add_argument("--input", required=True, help="输入图像路径")
        p.add_argument("--output", required=True, help="输出图像路径（请使用 .png）")

    p = sub.add_parser("eval", help="计算信息熵、相邻像素相关性等指标")
    p.add_argument("--original", required=True, help="原始明文图像")
    p.add_argument("--encrypted", required=True, help="待评估的密文图像")
    p.add_argument("--encrypted2", help="可选：另一幅密文，用于计算 NPCR / UACI")
    p.add_argument("--decrypted", help="可选：解密结果，用于计算相对原图的 PSNR")
    return parser


def cmd_encrypt(args, decrypt=False):
    cipher = CIPHERS[args.alg](args.key)
    image = load_image(args.input)
    result = cipher.decrypt(image) if decrypt else cipher.encrypt(image)
    save_image(result, args.output)
    print(f"{'解密' if decrypt else '加密'}完成：{args.output}  尺寸 {result.shape[1]}x{result.shape[0]}")
    print(f"像素数据 SHA-256：{image_digest(result)}")


def cmd_eval(args):
    original = load_image(args.original)
    encrypted = load_image(args.encrypted)
    report = {
        "熵/bit": round(entropy(encrypted), 4),
        "相邻像素相关性": {
            f"{name}": round(correlation(encrypted, direction), 4)
            for name, direction in (("水平", "horizontal"), ("垂直", "vertical"), ("对角", "diagonal"))
        },
    }
    if args.encrypted2:
        other = load_image(args.encrypted2)
        report.update({"NPCR/%": round(npcr(encrypted, other), 4), "UACI/%": round(uaci(encrypted, other), 4)})
    if args.decrypted:
        decrypted = load_image(args.decrypted)
        value = psnr(original, decrypted)
        report["解密图相对原图的PSNR/dB"] = "inf（逐像素完全一致）" if value == float("inf") else round(value, 2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "keygen":
        print(random_key(args.alg, args.size))
    elif args.command == "encrypt":
        cmd_encrypt(args)
    elif args.command == "decrypt":
        cmd_encrypt(args, decrypt=True)
    elif args.command == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
