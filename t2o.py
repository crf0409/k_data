#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Keras .h5 权重到 ONNX 导出脚本
==================================
此脚本用于加载 'utill_unetpp.py' 中训练好的 .h5 权重文件,
并将其转换为 ONNX 格式,以便于推理部署。

用法:
1. 确保已安装: pip install tf2onnx
2. 确保此脚本与 'utill_unetpp.py' 在同一目录
3. 运行:
   python t2o.py --weights "results/diff_unetpp.weights.h5" --output "results/diff_unetpp.onnx"
"""

import os
import argparse
import tensorflow as tf
import tf2onnx

try:
    from unet_enhans import Config, DiffusionConfig, build_diffusion_unetpp
except ImportError:
    print("\n[ERROR] 无法导入 'utill_unetpp.py'。")
    print("请确保此脚本与您原来的 (utill_unetpp.py) 脚本在同一个目录下。\n")
    exit(1)


def export_to_onnx(weights_path: str, onnx_path: str):
    """
    加载 Keras .h5 权重并导出为 ONNX。
    """
    print(f"[*] 目标权重文件: {weights_path}")
    print(f"[*] 目标 ONNX 输出: {onnx_path}")

    if not os.path.exists(weights_path):
        print(f"\n[ERROR] 权重文件未找到: {weights_path}")
        print("请先运行训练 (mode=train_diff) 来生成 .h5 文件。")
        return

    print("\n[1/4] 正在构建 UNet++ 推理模型...")
    model = build_diffusion_unetpp(
        input_shape=Config.IMAGE_SIZE,
        time_emb_dim=DiffusionConfig.TIME_EMB_DIM,
        base_width=DiffusionConfig.BASE_WIDTH,
        use_se=DiffusionConfig.USE_SE,
        depth=4
    )

    print("[2/4] 正在加载已训练的权重...")
    try:
        model.load_weights(weights_path)
        print("[*] 权重加载成功。")
    except Exception as e:
        print(f"\n[ERROR] 权重加载失败: {e}")
        print("请确保 'weights_path' 指向正确的 .h5 文件。")
        return

    input_signature = [
        tf.TensorSpec(
            # (None, H, W, 2) -> (BatchSize, 512, 512, 2)
            shape=(None, Config.IMAGE_HEIGHT, Config.IMAGE_WIDTH, 2),
            dtype=tf.float32,
            name="xt_and_baseline"  # 与模型定义中的 Input name 一致
        ),
        tf.TensorSpec(
            # (None, EmbDim) -> (BatchSize, 128)
            shape=(None, DiffusionConfig.TIME_EMB_DIM),
            dtype=tf.float32,
            name="t_emb"  # 与模型定义中的 Input name 一致
        )
    ]
    print("[3/4] 已定义输入签名 (支持动态 batch size)。")

    # 4. 转换模型
    #    opset=13 是一个比较稳定且被广泛支持的版本
    print("[4/4] 正在转换模型为 ONNX (opset=13)...")
    try:
        model_proto, _ = tf2onnx.convert.from_keras(
            model,
            input_signature=input_signature,
            opset=13
        )

        # 5. 保存 .onnx 文件
        os.makedirs(os.path.dirname(onnx_path) or ".", exist_ok=True)
        with open(onnx_path, "wb") as f:
            f.write(model_proto.SerializeToString())

        print("\n" + "="*72)
        print(f"[*] 成功! ONNX 模型已导出到: {onnx_path}")
        print("="*72)
        print("模型输入:")
        print(f"  1. {input_signature[0].name}: {input_signature[0].shape} (dtype={input_signature[0].dtype.name})")
        print(f"  2. {input_signature[1].name}: {input_signature[1].shape} (dtype={input_signature[1].dtype.name})")

    except Exception as e:
        print(f"\n[ERROR] ONNX 转换失败: {e}")
        print("转换过程中发生错误,请检查 tf2onnx 和 tensorflow 版本。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Keras .h5 to ONNX Exporter")
    parser.add_argument(
        "--weights",
        type=str,
        default="results/diff_unetpp.weights.h5",
        help="输入的 .h5 权重文件路径 (由 train_diff 模式生成)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/diff_unetpp.onnx",
        help="输出的 .onnx 文件路径"
    )
    args = parser.parse_args()

    export_to_onnx(args.weights, args.output)