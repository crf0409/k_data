#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
金属伪影减少 (MAR) - 条件扩散风格基线 (TensorFlow 2.17) - 多卡训练版本 - UNet++版本
============================================================
- 条件扩散:条件为 baseline(带伪影),网络预测 ε 或 v(v-pred 更稳)
- 训练:对 target 前向加噪得到 x_t,输入 [x_t, baseline] 与时间步 t 的嵌入
- 损失:mask 仅用于损失(区域加权 + 背景一致性),推理不需要 mask
- 采样:简化 DDIM(eta=0),默认 20 步
- 增强:SE 注意力、Cosine 调度、可调通道宽度
- 预览:训练后可一键保存对比 PNG
- **新增**: 多GPU训练支持 (MirroredStrategy)
- **本版新增**:损失函数更偏向于只改变 mask 周围(边界加权 + 远背景一致性)
- **UNet++版本**: 使用密集级联跳连的 Nested U-Net 架构

CLI:
  # 训练(扩散,多GPU)
  python unet_enhans.py --mode train_diff --epochs 20 --batch_size 4 \
      --timesteps 1000 --sample_steps 30

  # 推理生成 .npy
  python unet_enhans.py --mode infer_diff \
      --infer_glob "/home/siton01/yinggua/crf/k_data/head1/Baseline/*.raw" \
      --weights results/diff_unetpp.weights.h5 --sample_steps 20

  # 保存对比 PNG 预览
  python unet_enhans.py --mode preview_diff \
      --infer_glob "/home/siton01/yinggua/crf/k_data/head1/Baseline/*.raw" \
      --weights results/diff_unetpp.weights.h5 --sample_steps 20 --max_rows 4

- eps_mae: 10.3932 - loss: 14.4761 - mae_bg: 222.2549 - mae_in: 229.5414 - val_eps_mae: 7.0648 - val_loss: 10.6349 - val_mae_bg: 221.5009 - val_mae_in: 215.3264
      
"""

import os
import re
import glob
import json
import argparse
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# 固定种子
tf.random.set_seed(42)
np.random.seed(42)


# =========================
# 1) 配置
# =========================
class Config:
    DATA_ROOT = "/home/siton01/yinggua/crf/k_data"
    DATASETS = ["head1", "head2"]

    BASELINE_DIR = "Baseline"
    TARGET_DIR   = "Target"
    MASK_DIR     = "Mask"

    IMAGE_HEIGHT   = 512
    IMAGE_WIDTH    = 512
    IMAGE_CHANNELS = 1
    IMAGE_SIZE     = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)

    TRAIN_VAL_SPLIT = 0.8
    RANDOM_SEED     = 42
    BATCH_SIZE      = 4  # 每个GPU的batch size
    SHUFFLE_BUFFER  = 1000

    AUTOTUNE      = tf.data.AUTOTUNE
    PREFETCH_SIZE = tf.data.AUTOTUNE

    RESULTS_PATH = "results"

    DTYPE    = tf.float32
    NP_DTYPE = np.float32

    @classmethod
    def print_config(cls):
        print("="*72)
        print("当前配置")
        print("="*72)
        for k, v in cls.__dict__.items():
            if not k.startswith("_") and not callable(v):
                print(f"  {k}: {v}")
        print("="*72)


# =========================
# 2) 文件读取与工具
# =========================
def _infer_shape_from_name(basename: str) -> Tuple[int, int, int]:
    m = re.search(r'_(\d+)x(\d+)(?:x(\d+))?\.raw$', basename)
    if m:
        w = int(m.group(1)); h = int(m.group(2))
        c = int(m.group(3)) if m.group(3) else 1
        return (h, w, c)
    return Config.IMAGE_SIZE


def read_raw_file(filepath: str,
                  shape: Optional[Tuple[int, int, int]] = None,
                  dtype: str = 'float32',
                  auto_resize: bool = True) -> np.ndarray:
    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)
    np_dtype = np.dtype(dtype)
    if shape is None:
        shape = _infer_shape_from_name(os.path.basename(filepath))
    rows, cols, ch = shape

    with open(filepath, 'rb') as f:
        data = np.fromfile(f, dtype=np_dtype)

    total = rows * cols * ch
    if data.size < total:
        raise ValueError(f"文件大小不足以 reshape: {filepath}, {data.size} < {total}")

    data = data[:total].reshape(rows, cols, ch)  # (H, W, C)

    if auto_resize and (rows != Config.IMAGE_HEIGHT or cols != Config.IMAGE_WIDTH):
        t = tf.constant(data, dtype=tf.float32)
        t = tf.image.resize(t, [Config.IMAGE_HEIGHT, Config.IMAGE_WIDTH], method='bilinear')
        data = t.numpy()

    return data.astype(Config.NP_DTYPE)


def read_json_mask(filepath: str) -> Dict:
    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)
    with open(filepath, 'r') as f:
        return json.load(f)


def _dilate_binary_numpy(hard01: np.ndarray, ksize: int = 5) -> np.ndarray:
    """用 TensorFlow 的 max_pool 做一次 2D 膨胀,避免依赖 cv2/scipy。"""
    x = hard01.astype(np.float32)[None, ..., None]  # [1,H,W,1]
    k = tf.nn.max_pool2d(x, ksize=ksize, strides=1, padding='SAME')
    return k.numpy()[0, ..., 0]


def _gaussian_kernel(size=9, sigma=2.0):
    ax = np.arange(-size//2 + 1., size//2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    kernel = kernel / (np.sum(kernel) + 1e-8)
    return kernel.astype(np.float32)


def _gaussian_blur_numpy(img: np.ndarray, ksize: int = 9, sigma: float = 2.0) -> np.ndarray:
    """用 TF depthwise conv 做 2D 高斯模糊(float32-safe,核形状 [k,k,1,1])。"""
    ker = _gaussian_kernel(ksize, sigma).astype(np.float32)    # [k,k]
    ker = ker[:, :, None, None]                                # [k,k,1,1]
    x = img.astype(np.float32)[None, ..., None]                # [1,H,W,1]
    y = tf.nn.depthwise_conv2d(x, ker, strides=[1,1,1,1], padding='SAME')
    return y.numpy()[0, ..., 0]



def create_mask_from_json(mask_json: Optional[Dict],
                          shape: Tuple[int, int, int] = None,
                          baseline: Optional[np.ndarray] = None) -> np.ndarray:
    """
    真实项目:应解析 JSON 金属多边形并栅格化到 (H,W,1)。
    这里提供兜底策略:若没有 JSON,基于 baseline 强度估一个"软 mask"。
    """
    if shape is None:
        shape = Config.IMAGE_SIZE
    H, W, C = shape

    # TODO: 若 mask_json 提供多边形,可在此完成真实栅格化
    # 简化:如果 JSON 显示为全 0
    if mask_json is not None and mask_json.get("mask_is_all_zero", False):
        return np.zeros((H, W, C), dtype=np.float32)

    if baseline is not None:
        img = baseline.astype(np.float32).squeeze()  # (H,W)
        # 亮度阈值(选最亮 0.2%)
        p = np.percentile(img, 99.8)
        hard = (img >= p).astype(np.float32)
        # 轻度膨胀 + 模糊,得到软 mask
        hard = _dilate_binary_numpy(hard, ksize=5)
        soft = _gaussian_blur_numpy(hard, ksize=9, sigma=2.0)
        soft = (soft - soft.min()) / (soft.max() - soft.min() + 1e-6)
        return soft[..., None].astype(np.float32)

    # 实在没有,退化为全 1(不推荐,会让 bg 项无意义)
    return np.ones((H, W, C), dtype=np.float32)


# =========================
# 3) 数据集扫描
# =========================
class DatasetManager:
    def __init__(self, data_root: Optional[str] = None, dataset_names: Optional[List[str]] = None):
        self.data_root = data_root or Config.DATA_ROOT
        self.dataset_names = dataset_names or Config.DATASETS
        self.samples = self._scan()

    def _scan(self) -> List[Dict]:
        samples = []
        for dname in self.dataset_names:
            root = os.path.join(self.data_root, dname)
            if not os.path.exists(root):
                print(f"[WARN] 数据集不存在: {root}")
                continue

            bdir = os.path.join(root, Config.BASELINE_DIR)
            tdir = os.path.join(root, Config.TARGET_DIR)
            mdir = os.path.join(root, Config.MASK_DIR)

            bfiles = sorted(glob.glob(os.path.join(bdir, "*.raw")))
            for b in bfiles:
                base = os.path.basename(b)
                m = re.search(r'(img|sino)(\d+)', base)
                if not m:
                    print(f"[WARN] 无法从文件名提取ID: {base}")
                    continue
                prefix, img_id = m.group(1), m.group(2)

                t_glob = os.path.join(tdir, f"*nometal*{prefix}{img_id}*.raw")
                t_list = glob.glob(t_glob)
                if not t_list:
                    print(f"[WARN] 未找到 Target: {t_glob}")
                    continue

                m_glob = os.path.join(mdir, f"*metalinfo{img_id}.json")
                m_list = glob.glob(m_glob)
                mfile = m_list[0] if m_list else None

                samples.append({
                    "baseline": b,
                    "target": t_list[0],
                    "mask": mfile,
                    "dataset": dname,
                    "name": f"{prefix}{img_id}",
                    "id": img_id,
                    "prefix": prefix,
                })
        return samples

    def get(self, mode: str = "all", split: Optional[float] = None) -> List[Dict]:
        split = split or Config.TRAIN_VAL_SPLIT
        if mode == "all":
            return self.samples
        n = len(self.samples)
        n_train = int(n * split)
        idx = np.arange(n)
        rng = np.random.default_rng(Config.RANDOM_SEED)
        rng.shuffle(idx)
        if mode == "train":
            sel = idx[:n_train]
        elif mode == "val":
            sel = idx[n_train:]
        else:
            raise ValueError("mode 必须为 train/val/all")
        return [self.samples[i] for i in sel]

    def print_stats(self):
        total = len(self.samples)
        n_train = int(total * Config.TRAIN_VAL_SPLIT)
        n_val = total - n_train
        print("\n" + "="*72)
        print("数据集统计")
        print("="*72)
        print(f"总样本数: {total}")
        print(f"训练集: {n_train} ({Config.TRAIN_VAL_SPLIT*100:.1f}%)")
        print(f"验证集: {n_val} ({(1-Config.TRAIN_VAL_SPLIT)*100:.1f}%)")
        byset = {}
        for s in self.samples:
            byset[s["dataset"]] = byset.get(s["dataset"], 0) + 1
        print("各子集样本数:")
        for k, v in byset.items():
            print(f"  {k}: {v}")
        print("="*72)


# =========================
# 4) tf.data 加载器
# =========================
class MARDataLoader:
    def __init__(self, data_root: Optional[str] = None,
                 dataset_names: Optional[List[str]] = None,
                 use_mask: bool = False):
        self.data_root = data_root or Config.DATA_ROOT
        self.dataset_names = dataset_names or Config.DATASETS
        self.use_mask = use_mask
        self.manager = DatasetManager(self.data_root, self.dataset_names)

    def _load_one(self, meta: Dict):
        x = read_raw_file(meta["baseline"])
        y = read_raw_file(meta["target"])
        if self.use_mask:
            j = read_json_mask(meta["mask"]) if meta["mask"] else None
            m = create_mask_from_json(j, shape=Config.IMAGE_SIZE, baseline=x)
            return x, y, m
        else:
            return x, y

    def _gen(self, samples: List[Dict]):
        for s in samples:
            try:
                yield self._load_one(s)
            except Exception as e:
                print(f"[WARN] 加载失败 {s['name']}: {e}")

    def create_dataset(self, mode: str = "train",
                       batch_size: Optional[int] = None,
                       shuffle: bool = True,
                       repeat: bool = True,
                       augment: bool = False) -> tf.data.Dataset:
        batch_size = batch_size or Config.BATCH_SIZE
        samples = self.manager.get(mode=mode)

        if self.use_mask:
            out_sig = (
                tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE),
                tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE),
                tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE),
            )
        else:
            out_sig = (
                tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE),
                tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE),
            )

        ds = tf.data.Dataset.from_generator(lambda: self._gen(samples),
                                            output_signature=out_sig)
        if shuffle:
            ds = ds.shuffle(buffer_size=min(Config.SHUFFLE_BUFFER, len(samples)),
                            seed=Config.RANDOM_SEED)
        if augment and mode == "train":
            ds = ds.map(self._augment, num_parallel_calls=Config.AUTOTUNE)

        ds = ds.batch(batch_size, drop_remainder=True)  # 丢弃不完整的batch
        if repeat:
            ds = ds.repeat()
        ds = ds.prefetch(Config.PREFETCH_SIZE)
        return ds

    def _augment(self, *args):
        if self.use_mask:
            x, y, m = args
        else:
            x, y = args
            m = None

        do_lr = tf.random.uniform(()) > 0.5
        x = tf.cond(do_lr, lambda: tf.image.flip_left_right(x), lambda: x)
        y = tf.cond(do_lr, lambda: tf.image.flip_left_right(y), lambda: y)
        if m is not None:
            m = tf.cond(do_lr, lambda: tf.image.flip_left_right(m), lambda: m)

        do_ud = tf.random.uniform(()) > 0.5
        x = tf.cond(do_ud, lambda: tf.image.flip_up_down(x), lambda: x)
        y = tf.cond(do_ud, lambda: tf.image.flip_up_down(y), lambda: y)
        if m is not None:
            m = tf.cond(do_ud, lambda: tf.image.flip_up_down(m), lambda: m)

        k = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
        x = tf.image.rot90(x, k)
        y = tf.image.rot90(y, k)
        if m is not None:
            m = tf.image.rot90(m, k)

        return (x, y, m) if self.use_mask else (x, y)

    def steps_per_epoch(self, mode: str, batch_size: Optional[int] = None) -> int:
        batch_size = batch_size or Config.BATCH_SIZE
        return max(1, len(self.manager.get(mode=mode)) // batch_size)


# =========================
# 5) 可视化
# =========================
def visualize_samples(dataset: tf.data.Dataset,
                      use_mask: bool = False, num: int = 4,
                      save_path: Optional[str] = None):
    for batch in dataset.take(1):
        if use_mask:
            xb, yb, mb = batch
        else:
            xb, yb = batch
            mb = None

        n = min(num, xb.shape[0])
        cols = 4 if use_mask else 3
        fig, axes = plt.subplots(n, cols, figsize=(4*cols, 4*n))
        axes = np.atleast_2d(axes)

        for i in range(n):
            x = xb[i].numpy().squeeze()
            y = yb[i].numpy().squeeze()
            diff = np.abs(x - y)
            axes[i, 0].imshow(x, cmap="gray"); axes[i, 0].set_title("Baseline"); axes[i, 0].axis("off")
            axes[i, 1].imshow(y, cmap="gray"); axes[i, 1].set_title("Target");   axes[i, 1].axis("off")
            axes[i, 2].imshow(diff, cmap="hot"); axes[i, 2].set_title("Diff");   axes[i, 2].axis("off")
            if use_mask:
                m = mb[i].numpy().squeeze()
                axes[i, 3].imshow(m, cmap="gray"); axes[i, 3].set_title("Mask"); axes[i, 3].axis("off")

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[INFO] 样本可视化已保存: {save_path}")
        else:
            plt.show()
        plt.close()


# =========================
# 6) 扩散:时序、嵌入与 UNet++
# =========================
class DiffusionConfig:
    TIMESTEPS = 1000
    BETA_START = 1e-4
    BETA_END = 2e-2
    TIME_EMB_DIM = 128  # 时间步嵌入维度
    # 新增:更强的默认设置
    PRED_TYPE = "v"          # "eps" 或 "v"
    USE_SE = True            # ResBlock 引入 SE 注意力
    BASE_WIDTH = 48          # 基础通道数(可设 48/64)
    SCHEDULE = "cosine"      # "cosine" 或 "linear"


class DiffusionSchedule:
    """线性 beta 调度;提供 beta_t、alpha_t、alpha_bar_t"""
    def __init__(self, timesteps=DiffusionConfig.TIMESTEPS, beta_start=DiffusionConfig.BETA_START, beta_end=DiffusionConfig.BETA_END):
        betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float32)
        alphas = 1.0 - betas
        alpha_bars = np.cumprod(alphas, axis=0)

        self.timesteps = timesteps
        self.betas = tf.constant(betas, tf.float32)            # [T]
        self.alphas = tf.constant(alphas, tf.float32)          # [T]
        self.alpha_bars = tf.constant(alpha_bars, tf.float32)  # [T]

    def gather(self, x: tf.Tensor, t: tf.Tensor):
        """x: [T], t: [B] int32 -> [B]"""
        return tf.gather(x, t)


class CosineDiffusionSchedule(DiffusionSchedule):
    """改为 cosine 累乘 ᾱ,更稳"""
    def __init__(self, timesteps=DiffusionConfig.TIMESTEPS, s: float = 0.008):
        steps = timesteps
        t = np.linspace(0, steps, steps + 1, dtype=np.float32) / steps
        alphas_cumprod = np.cos(((t + s) / (1.0 + s)) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = np.clip(betas, 1e-8, 0.999)

        self.timesteps = timesteps
        self.betas = tf.constant(betas, tf.float32)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = tf.math.cumprod(self.alphas)


def sinusoidal_embedding(t: tf.Tensor, dim: int) -> tf.Tensor:
    """t: [B] int32 -> [B, dim] sinusoidal embeddings (float32-safe)"""
    t = tf.cast(t, tf.float32)[:, None]  # [B,1]
    half = dim // 2
    # 全部用 tf.float32,避免 float64 混入
    start = tf.math.log(tf.constant(1.0, dtype=tf.float32))
    end   = tf.math.log(tf.constant(10000.0, dtype=tf.float32))
    freqs = tf.exp(tf.linspace(start, end, half))             # [half] float32
    args = t * freqs[None, :]                                  # [B, half]
    emb = tf.concat([tf.sin(args), tf.cos(args)], axis=-1)     # [B, 2*half]
    if dim % 2 == 1:
        emb = tf.pad(emb, [[0, 0], [0, 1]])
    return emb  # [B, dim], float32



def time_mlp(t_emb: tf.Tensor, out_dim: int, name: str):
    x = tf.keras.layers.Dense(out_dim, activation='swish', name=f"{name}_fc1")(t_emb)
    x = tf.keras.layers.Dense(out_dim, activation=None, name=f"{name}_fc2")(x)
    return x  # [B, out_dim]


def add_time_cond(x: tf.Tensor, t_emb_proj: tf.Tensor):
    """
    纯 Keras 实现的时间条件加法(修复 KerasTensor 报错):
    - 先 Reshape((1,1,-1)),再 Add(),利用广播到 [B,H,W,C]
    """
    t_proj = tf.keras.layers.Reshape((1, 1, -1))(t_emb_proj)
    return tf.keras.layers.Add()([x, t_proj])


def se_block(x, ratio=8, name=None):
    c = x.shape[-1]
    se = tf.keras.layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)
    se = tf.keras.layers.Dense(max(int(c)//ratio, 1), activation="swish", name=f"{name}_fc1")(se)
    se = tf.keras.layers.Dense(int(c), activation="sigmoid", name=f"{name}_fc2")(se)
    se = tf.keras.layers.Reshape((1, 1, int(c)), name=f"{name}_reshape")(se)
    return tf.keras.layers.Multiply(name=f"{name}_scale")([x, se])


def conv_block(x, filters, name, use_se=False):
    skip = x
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", name=f"{name}_conv1")(x)
    x = tf.keras.layers.GroupNormalization(groups=8, epsilon=1e-5, name=f"{name}_gn1")(x)
    x = tf.keras.layers.Activation("swish", name=f"{name}_act1")(x)
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", name=f"{name}_conv2")(x)
    x = tf.keras.layers.GroupNormalization(groups=8, epsilon=1e-5, name=f"{name}_gn2")(x)
    if skip.shape[-1] != filters:
        skip = tf.keras.layers.Conv2D(filters, 1, padding="same", name=f"{name}_skip")(skip)
    x = tf.keras.layers.Add(name=f"{name}_add")([x, skip])
    x = tf.keras.layers.Activation("swish", name=f"{name}_act2")(x)
    if use_se:
        x = se_block(x, name=f"{name}_se")
    return x


def build_diffusion_unetpp(input_shape: Tuple[int, int, int] = None,
                           time_emb_dim: int = DiffusionConfig.TIME_EMB_DIM,
                           base_width: int = DiffusionConfig.BASE_WIDTH,
                           use_se: bool = DiffusionConfig.USE_SE,
                           depth: int = 4) -> tf.keras.Model:
    """
    UNet++ (Nested U-Net) 架构:
    - 密集的跳连:每个解码器节点从所有编码器路径接收跳连
    - 嵌套的解码器路径:形成网格状结构
    - depth: 网络深度,默认4层
    
    节点命名规则: X^i_j
    - i: 下采样级别(0=原始分辨率, 1,2,3...=逐步下采样)
    - j: 沿上采样路径的密度级别(0=骨干编码器, 1,2,3...=嵌套解码器路径)
    
    例如 depth=4 时:
    X^0_0 ────→ X^0_1 ────→ X^0_2 ────→ X^0_3 ────→ X^0_4 (输出)
      ↓   ↗       ↓   ↗       ↓   ↗       ↓   ↗
    X^1_0 ────→ X^1_1 ────→ X^1_2 ────→ X^1_3
      ↓   ↗       ↓   ↗       ↓   ↗
    X^2_0 ────→ X^2_1 ────→ X^2_2
      ↓   ↗       ↓   ↗
    X^3_0 ────→ X^3_1 (瓶颈层)
    """
    if input_shape is None:
        input_shape = Config.IMAGE_SIZE  # (H,W,1)

    bw = base_width
    in_img = tf.keras.Input(shape=(input_shape[0], input_shape[1], 2), name="xt_and_baseline")  # 2通道
    t_in = tf.keras.Input(shape=(time_emb_dim,), name="t_emb")

    # 存储所有节点,用于密集连接
    # nodes[i][j] 表示 X^i_j
    nodes = [[None for _ in range(depth - i)] for i in range(depth)]
    
    # ==================== 编码器路径 (j=0 列) ====================
    # X^0_0: 输入层
    nodes[0][0] = conv_block(in_img, bw, "enc_X00", use_se=use_se)
    t_proj = time_mlp(t_in, bw, "t_X00")
    nodes[0][0] = add_time_cond(nodes[0][0], t_proj)
    
    # X^1_0, X^2_0, X^3_0: 下采样层
    for i in range(1, depth):
        filters = bw * (2 ** i)
        # 下采样前一层
        down = tf.keras.layers.MaxPooling2D(name=f"pool_X{i-1}0")(nodes[i-1][0])
        # 卷积块
        nodes[i][0] = conv_block(down, filters, f"enc_X{i}0", use_se=use_se)
        # 时间嵌入
        t_proj = time_mlp(t_in, filters, f"t_X{i}0")
        nodes[i][0] = add_time_cond(nodes[i][0], t_proj)
    
    # ==================== 嵌套解码器路径 (j>0 列) ====================
    # 从 j=1 开始,按列填充
    for j in range(1, depth):
        # 对于第 j 列,我们只需要填充 i=0 到 depth-j-1 的节点
        for i in range(depth - j):
            filters = bw * (2 ** i)
            
            # 上采样来自 X^(i+1)_(j-1)
            up = tf.keras.layers.UpSampling2D(name=f"up_X{i}{j}")(nodes[i+1][j-1])
            up = tf.keras.layers.Conv2D(filters, 2, padding="same", 
                                        activation="swish", name=f"upconv_X{i}{j}")(up)
            
            # 密集跳连:拼接所有 X^i_k, k=0 到 j-1
            skip_connections = [nodes[i][k] for k in range(j)]
            skip_connections.append(up)
            
            # 拼接所有跳连
            concat = tf.keras.layers.Concatenate(name=f"concat_X{i}{j}")(skip_connections)
            
            # 卷积块处理
            nodes[i][j] = conv_block(concat, filters, f"dec_X{i}{j}", use_se=use_se)
            
            # 时间嵌入
            t_proj = time_mlp(t_in, filters, f"t_X{i}{j}")
            nodes[i][j] = add_time_cond(nodes[i][j], t_proj)
    
    # ==================== 输出层 ====================
    # 最终输出来自 X^0_(depth-1)
    out = tf.keras.layers.Conv2D(1, 1, padding="same", activation="linear", name="out")(nodes[0][depth-1])
    
    model = tf.keras.Model(inputs=[in_img, t_in], outputs=out, name="DiffusionUNetPlusPlus_MAR")
    return model


# =========================
# 7) 训练封装(扩散目标 + 掩码先验损失)
# =========================
class PriorLossWeights:
    # 变量项(ε或v)内外权重基线
    W_IN = 4.0
    W_BG = 1.0

    # 背景一致性项系数:仅在"远背景"作用
    LAMBDA_BG_RES = 0.1

    # ===== 新增:边界与缓冲区参数 =====
    EDGE_RADIUS = 7     # 形态学 radius,用于生成"边界环带"
    MARGIN_RADIUS = 9   # 背景一致性的"缓冲带"半径(离mask这么近的背景不约束)
    EDGE_BOOST = 3.0    # 边界权重相对 mask 内部的加成倍数
    EPS = 1e-6


def _ensure_mask01(mask):
    mask = tf.cast(mask, tf.float32)
    mmax = tf.reduce_max(mask)
    mask = tf.where(mmax > 1.0, mask / (mmax + 1e-6), mask)
    return tf.clip_by_value(mask, 0.0, 1.0)


class DiffusionMARTrainer(tf.keras.Model):
    """
    - base: 条件扩散 UNet++(预测 ε 或 v)
    - schedule: DiffusionSchedule / CosineDiffusionSchedule
    - 数据: (baseline x, target y, mask m)
    - 损失: 边界加权变量(ε或v)预测 + 远背景一致性(ŷ0 与 x 的差异仅在远背景约束)
    """
    def __init__(self, base: tf.keras.Model, schedule,
                 w_in: float = PriorLossWeights.W_IN,
                 w_bg: float = PriorLossWeights.W_BG,
                 lambda_bg_res: float = PriorLossWeights.LAMBDA_BG_RES,
                 pred_type: str = "v"):
        super().__init__()
        self.base = base
        self.schedule = schedule
        self.w_in = tf.constant(w_in, tf.float32)
        self.w_bg = tf.constant(w_bg, tf.float32)
        self.lambda_bg_res = tf.constant(lambda_bg_res, tf.float32)
        self.pred_type = pred_type  # "eps" 或 "v"

        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.var_mae = tf.keras.metrics.Mean(name="eps_mae")  # 名字为兼容日志
        self.mae_in = tf.keras.metrics.Mean(name="mae_in")
        self.mae_bg = tf.keras.metrics.Mean(name="mae_bg")

    @property
    def metrics(self):
        return [self.loss_tracker, self.var_mae, self.mae_in, self.mae_bg]

    def call(self, inputs, training=False):
        """用于构建包装器。主要用于模型保存，实际训练使用 train_step。"""
        # 检查输入格式
        if isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            xt_and_x, t_emb = inputs
            return self.base([xt_and_x, t_emb], training=training)
        else:
            # 不支持的输入格式
            # 返回一个占位张量以避免构建错误
            # 实际训练使用 train_step，不会调用这个分支
            raise ValueError(
                "DiffusionMARTrainer.call() requires inputs as a list/tuple of "
                "(xt_and_x, t_emb). Please manually build the model before calling fit()."
            )

    # ---- 形态学工具:使用 max-pool 实现 dilate/erode ----
    @staticmethod
    def _maxpool01(x, k):
        # x: [B,H,W,1] in [0,1]
        if isinstance(k, int):
            k = [1, k, k, 1]
        return tf.nn.max_pool2d(x, ksize=k, strides=1, padding='SAME')

    @classmethod
    def _dilate01(cls, m01, k):
        return cls._maxpool01(m01, k)

    @classmethod
    def _erode01(cls, m01, k):
        return 1.0 - cls._maxpool01(1.0 - m01, k)

    @classmethod
    def _edge_band01(cls, m01, radius):
        # 厚边环带:dilate - erode ∈ [0,1]
        dil = cls._dilate01(m01, radius)
        ero = cls._erode01(m01, radius)
        band = tf.nn.relu(dil - ero)
        # 归一化到 [0,1]
        maxv = tf.reduce_max(band, axis=[1,2,3], keepdims=True)
        band = tf.where(maxv > 0, band / (maxv + PriorLossWeights.EPS), band)
        return tf.clip_by_value(band, 0.0, 1.0)

    @classmethod
    def _far_background01(cls, m01, margin_radius):
        # 远背景 = 不在 mask 膨胀 margin 以内的区域
        near = cls._dilate01(m01, margin_radius)   # mask 扩大一个缓冲带
        far_bg = 1.0 - near
        return tf.clip_by_value(far_bg, 0.0, 1.0)

    @classmethod
    def _build_weight_maps(cls, m01):
        """
        返回:
          w_var_map : 变量项(ε或v)的像素加权图,更重视 mask 内 + 边界环带(环带>内部)
          far_bg    : 背景一致性项仅在远背景上作用的掩码
        """
        # 边界环带
        band = cls._edge_band01(m01, PriorLossWeights.EDGE_RADIUS)

        # 变量损失权重:
        #   - 基于原来的 (W_BG in bg, W_IN in mask)
        #   - 对边界环带额外 * EDGE_BOOST,使"更偏向改变 mask 周围"
        w_bg_part = PriorLossWeights.W_BG * (1.0 - m01)
        w_in_part = PriorLossWeights.W_IN * m01
        w_edge_boost = PriorLossWeights.EDGE_BOOST * band * m01   # 只在 mask 内边缘加成
        w_var_map = w_bg_part + w_in_part + w_edge_boost

        # 归一化避免失衡(按 batch 内像素平均归一)
        mean_w = tf.reduce_mean(w_var_map, axis=[1,2,3], keepdims=True)
        w_var_map = tf.where(mean_w > 0, w_var_map / (mean_w + PriorLossWeights.EPS), w_var_map)

        # 背景一致性掩码:只在"远离mask"的背景处约束
        far_bg = cls._far_background01(m01, PriorLossWeights.MARGIN_RADIUS)
        return w_var_map, far_bg

    def _add_noise(self, y_true: tf.Tensor, t: tf.Tensor, eps: tf.Tensor):
        a_bar_t = self.schedule.gather(self.schedule.alpha_bars, t)  # [B]
        a_bar_t = a_bar_t[:, None, None, None]  # [B,1,1,1]
        sqrt_ab = tf.sqrt(a_bar_t)
        sqrt_1m = tf.sqrt(1.0 - a_bar_t)
        x_t = sqrt_ab * y_true + sqrt_1m * eps
        return x_t

    def train_step(self, data):
        # data: (x, y, m)
        x, y, m = data
        B = tf.shape(x)[0]
        m01 = _ensure_mask01(m)

        # 随机时间步
        t = tf.random.uniform([B], 0, self.schedule.timesteps, dtype=tf.int32)
        # 随机噪声
        eps = tf.random.normal(tf.shape(y), dtype=tf.float32)
        # 前向加噪
        x_t = self._add_noise(y, t, eps)

        # 准备权重图
        w_var_map, far_bg = self._build_weight_maps(m01)

        with tf.GradientTape() as tape:
            # 嵌入时间
            t_emb = sinusoidal_embedding(t, self.base.input[1].shape[-1])
            # 拼接 x_t, x
            xt_and_x = tf.concat([x_t, x], axis=-1)  # [B,H,W,2]
            # 预测
            pred_var = self.base([xt_and_x, t_emb], training=True)

            # ===== 损失项1: 变量(ε或v)预测 =====
            if self.pred_type == "v":
                a_bar_t = self.schedule.gather(self.schedule.alpha_bars, t)[:, None, None, None]
                sqrt_ab = tf.sqrt(a_bar_t)
                sqrt_1m = tf.sqrt(1.0 - a_bar_t)
                target_v = sqrt_ab * eps - sqrt_1m * y
                var_loss = tf.abs(pred_var - target_v) * w_var_map
            else:  # "eps"
                var_loss = tf.abs(pred_var - eps) * w_var_map

            var_loss = tf.reduce_mean(var_loss)

            # ===== 损失项2: 远背景一致性 =====
            # 从 pred_var 推出 x0_hat
            a_bar_t = self.schedule.gather(self.schedule.alpha_bars, t)[:, None, None, None]
            sqrt_ab = tf.sqrt(a_bar_t)
            sqrt_1m = tf.sqrt(1.0 - a_bar_t)

            if self.pred_type == "v":
                x0_hat = sqrt_ab * x_t - sqrt_1m * pred_var
            else:
                x0_hat = (x_t - sqrt_1m * pred_var) / (sqrt_ab + 1e-6)

            # 在远背景处,约束 x0_hat ≈ x
            bg_res = tf.abs(x0_hat - x) * far_bg
            bg_loss = tf.reduce_mean(bg_res)

            # 总损失
            total_loss = var_loss + self.lambda_bg_res * bg_loss

        # 更新
        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        # 指标
        self.loss_tracker.update_state(total_loss)
        self.var_mae.update_state(var_loss)
        self.mae_in.update_state(tf.reduce_sum(tf.abs(pred_var - eps) * m01) / (tf.reduce_sum(m01) + 1e-6))
        self.mae_bg.update_state(tf.reduce_sum(tf.abs(pred_var - eps) * (1.0 - m01)) / (tf.reduce_sum(1.0 - m01) + 1e-6))

        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y, m = data
        B = tf.shape(x)[0]
        m01 = _ensure_mask01(m)
        t = tf.random.uniform([B], 0, self.schedule.timesteps, dtype=tf.int32)
        eps = tf.random.normal(tf.shape(y), dtype=tf.float32)
        x_t = self._add_noise(y, t, eps)
        w_var_map, far_bg = self._build_weight_maps(m01)

        t_emb = sinusoidal_embedding(t, self.base.input[1].shape[-1])
        xt_and_x = tf.concat([x_t, x], axis=-1)
        pred_var = self.base([xt_and_x, t_emb], training=False)

        if self.pred_type == "v":
            a_bar_t = self.schedule.gather(self.schedule.alpha_bars, t)[:, None, None, None]
            sqrt_ab = tf.sqrt(a_bar_t)
            sqrt_1m = tf.sqrt(1.0 - a_bar_t)
            target_v = sqrt_ab * eps - sqrt_1m * y
            var_loss = tf.abs(pred_var - target_v) * w_var_map
        else:
            var_loss = tf.abs(pred_var - eps) * w_var_map

        var_loss = tf.reduce_mean(var_loss)

        a_bar_t = self.schedule.gather(self.schedule.alpha_bars, t)[:, None, None, None]
        sqrt_ab = tf.sqrt(a_bar_t)
        sqrt_1m = tf.sqrt(1.0 - a_bar_t)
        if self.pred_type == "v":
            x0_hat = sqrt_ab * x_t - sqrt_1m * pred_var
        else:
            x0_hat = (x_t - sqrt_1m * pred_var) / (sqrt_ab + 1e-6)

        bg_res = tf.abs(x0_hat - x) * far_bg
        bg_loss = tf.reduce_mean(bg_res)
        total_loss = var_loss + self.lambda_bg_res * bg_loss

        self.loss_tracker.update_state(total_loss)
        self.var_mae.update_state(var_loss)
        self.mae_in.update_state(tf.reduce_sum(tf.abs(pred_var - eps) * m01) / (tf.reduce_sum(m01) + 1e-6))
        self.mae_bg.update_state(tf.reduce_sum(tf.abs(pred_var - eps) * (1.0 - m01)) / (tf.reduce_sum(1.0 - m01) + 1e-6))

        return {m.name: m.result() for m in self.metrics}


# =========================
# 8) 训练与推理
# =========================
def train_diffusion_mar(epochs: int = 50,
                        batch_size: int = 16,
                        lr: float = 1e-4,
                        timesteps: int = 1000,
                        beta_start: float = 1e-4,
                        beta_end: float = 2e-2,
                        export_weights: str = "results/diff_unetpp.weights.h5"):
    """多GPU训练 UNet++扩散模型"""
    strategy = tf.distribute.MirroredStrategy()
    num_devices = strategy.num_replicas_in_sync
    print(f"[INFO] 检测到 {num_devices} 个设备")

    global_batch = batch_size
    
    # 确保 batch_size 能被设备数整除
    if global_batch % num_devices != 0:
        adjusted_batch = (global_batch // num_devices) * num_devices
        print(f"[WARNING] batch_size={global_batch} 不能被设备数 {num_devices} 整除")
        print(f"[WARNING] 自动调整为 {adjusted_batch}")
        global_batch = adjusted_batch
    
    per_replica_batch = global_batch // num_devices
    print(f"[INFO] 全局 batch_size={global_batch}, 每个副本 batch_size={per_replica_batch}")
    
    if per_replica_batch < 1:
        raise ValueError(f"每个副本的 batch_size={per_replica_batch} 太小，请增加全局 batch_size 或减少 GPU 数量")

    with strategy.scope():
        schedule = CosineDiffusionSchedule(timesteps) if DiffusionConfig.SCHEDULE == "cosine" \
                   else DiffusionSchedule(timesteps, beta_start, beta_end)

        base = build_diffusion_unetpp(Config.IMAGE_SIZE, DiffusionConfig.TIME_EMB_DIM,
                                      base_width=DiffusionConfig.BASE_WIDTH,
                                      use_se=DiffusionConfig.USE_SE,
                                      depth=4)  # UNet++深度
        
        print("[INFO] UNet++ 模型架构:")
        base.summary()

        wrapper = DiffusionMARTrainer(base, schedule, pred_type=DiffusionConfig.PRED_TYPE)
        
        # 手动构建模型 - 在编译前构建
        print("[INFO] 手动构建模型...")
        try:
            dummy_xt_and_x = tf.zeros((per_replica_batch, Config.IMAGE_HEIGHT, Config.IMAGE_WIDTH, 2), dtype=tf.float32)
            dummy_t_emb = tf.zeros((per_replica_batch, DiffusionConfig.TIME_EMB_DIM), dtype=tf.float32)
            _ = wrapper([dummy_xt_and_x, dummy_t_emb], training=False)
            print(f"[INFO] 模型构建完成, built={wrapper.built}")
        except Exception as e:
            print(f"[WARNING] 手动构建失败: {e}")
            print("[INFO] 尝试使用 build() 方法...")
            # 尝试使用 build 方法
            wrapper.build(input_shape=[(per_replica_batch, Config.IMAGE_HEIGHT, Config.IMAGE_WIDTH, 2),
                                      (per_replica_batch, DiffusionConfig.TIME_EMB_DIM)])
            print(f"[INFO] build() 完成, built={wrapper.built}")
        
        wrapper.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=lr))

    loader = MARDataLoader(use_mask=True)
    loader.manager.print_stats()

    train_ds = loader.create_dataset("train", batch_size=per_replica_batch,
                                    shuffle=True, repeat=True, augment=True)
    val_ds = loader.create_dataset("val", batch_size=per_replica_batch,
                                  shuffle=False, repeat=True, augment=False)

    train_ds = strategy.experimental_distribute_dataset(train_ds)
    val_ds = strategy.experimental_distribute_dataset(val_ds)

    steps_train = loader.steps_per_epoch("train", per_replica_batch)
    steps_val = loader.steps_per_epoch("val", per_replica_batch)
    
    print(f"[INFO] 训练步数/epoch: {steps_train}")
    print(f"[INFO] 验证步数/epoch: {steps_val}")
    print(f"[INFO] 训练样本数: {len(loader.manager.get('train'))}")
    print(f"[INFO] 验证样本数: {len(loader.manager.get('val'))}")
    print(f"[INFO] 由于使用 drop_remainder=True，不完整的批次将被丢弃")

    os.makedirs(Config.RESULTS_PATH, exist_ok=True)
    ckpt_cb = tf.keras.callbacks.ModelCheckpoint(
        export_weights, save_weights_only=True, save_best_only=True, monitor="val_loss")
    csv_cb = tf.keras.callbacks.CSVLogger(os.path.join(Config.RESULTS_PATH, "train_log_unetpp.csv"))

    print("\n" + "="*72)
    print("开始训练 UNet++ 扩散模型")
    print("="*72)
    wrapper.fit(train_ds, epochs=epochs, steps_per_epoch=steps_train,
                validation_data=val_ds, validation_steps=steps_val,
                callbacks=[ckpt_cb, csv_cb], verbose=1)

    print(f"[OK] 训练完成,权重已保存: {export_weights}")


def ddim_steps_indices(total_steps: int, sample_steps: int) -> List[int]:
    """生成 DDIM 采样步序列"""
    if sample_steps >= total_steps:
        return list(range(total_steps-1, -1, -1))
    step = total_steps // sample_steps
    return list(range(total_steps-1, -1, -step))


def diffusion_infer_folder(weights_path: str,
                           baseline_files: List[str],
                           timesteps: int = 1000,
                           beta_start: float = 1e-4,
                           beta_end: float = 2e-2,
                           sample_steps: int = 20,
                           save_dir: str = "results/infer_diff"):
    """批量推理并保存 .npy"""
    os.makedirs(save_dir, exist_ok=True)
    schedule = CosineDiffusionSchedule(timesteps) if DiffusionConfig.SCHEDULE == "cosine" \
               else DiffusionSchedule(timesteps, beta_start, beta_end)
    model = build_diffusion_unetpp(Config.IMAGE_SIZE, DiffusionConfig.TIME_EMB_DIM,
                                   base_width=DiffusionConfig.BASE_WIDTH,
                                   use_se=DiffusionConfig.USE_SE,
                                   depth=4)
    model.load_weights(weights_path)

    T = schedule.timesteps
    idxs = ddim_steps_indices(T, sample_steps)
    print(f"[INFO] DDIM 采样步数: {len(idxs)}, 索引示例: {idxs[:5]}...")

    for fp in baseline_files:
        print(f"[推理] {os.path.basename(fp)}")
        x_cond = read_raw_file(fp).astype(np.float32)[None, ...]  # [1,H,W,1]
        x_t = tf.random.normal(tf.shape(x_cond), dtype=tf.float32)

        for idx in idxs:
            t = tf.constant([idx], dtype=tf.int32)
            a_bar_t = tf.gather(schedule.alpha_bars, t)
            sqrt_ab = tf.sqrt(a_bar_t)[:, None, None, None]
            sqrt_1m = tf.sqrt(1.0 - a_bar_t)[:, None, None, None]
            t_emb = sinusoidal_embedding(t, DiffusionConfig.TIME_EMB_DIM)
            inp = tf.concat([x_t, x_cond], axis=-1)  # [1,H,W,2]

            if DiffusionConfig.PRED_TYPE == "v":
                v_pred = model([inp, t_emb], training=False)
                x0_hat = (sqrt_ab * x_t) - (sqrt_1m * v_pred)
                eps_pred = (sqrt_1m * x_t) + (sqrt_ab * v_pred)
            else:
                eps_pred = model([inp, t_emb], training=False)
                x0_hat = (x_t - sqrt_1m * eps_pred) / (sqrt_ab + 1e-6)

            # DDIM (eta=0)
            t_prev = tf.constant([max(0, idx-1)], dtype=tf.int32)
            a_bar_prev = tf.gather(schedule.alpha_bars, t_prev)
            sqrt_ab_prev = tf.sqrt(a_bar_prev)[:, None, None, None]
            sqrt_1m_prev = tf.sqrt(1.0 - a_bar_prev)[:, None, None, None]
            x_t = sqrt_ab_prev * x0_hat + sqrt_1m_prev * eps_pred

        y_hat = x0_hat[0].numpy()  # [H,W,1]
        np.save(os.path.join(save_dir, f"{Path(fp).stem}_diffusion.npy"), y_hat)

    print(f"[OK] 扩散推理完成,结果保存到:{save_dir}")


def save_preview_grid(weights_path: str,
                      infer_glob: str,
                      timesteps: int = 1000,
                      beta_start: float = 1e-4,
                      beta_end: float = 2e-2,
                      sample_steps: int = 20,
                      max_rows: int = 4,
                      save_path: str = "results/preview_diffusion_unetpp.png"):
    """保存若干张 Baseline/Output/Diff 对比图到 PNG。"""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    files = sorted(glob.glob(infer_glob))[:max_rows]
    if not files:
        raise ValueError(f"未匹配到文件: {infer_glob}")

    schedule = CosineDiffusionSchedule(timesteps) if DiffusionConfig.SCHEDULE == "cosine" \
               else DiffusionSchedule(timesteps, beta_start, beta_end)
    model = build_diffusion_unetpp(Config.IMAGE_SIZE, DiffusionConfig.TIME_EMB_DIM,
                                   base_width=DiffusionConfig.BASE_WIDTH,
                                   use_se=DiffusionConfig.USE_SE,
                                   depth=4)
    model.load_weights(weights_path)

    T = schedule.timesteps
    idxs = ddim_steps_indices(T, sample_steps)

    rows = len(files)
    fig, axes = plt.subplots(rows, 3, figsize=(12, 4*rows))
    if rows == 1:
        axes = np.expand_dims(axes, 0)

    def norm01(a):
        a = a.astype(np.float32)
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)
        a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
        return a

    for r, fp in enumerate(files):
        x_cond = read_raw_file(fp).astype(np.float32)[None, ...]
        x_t = tf.random.normal(tf.shape(x_cond), dtype=tf.float32)

        for idx in idxs:
            t = tf.constant([idx], dtype=tf.int32)
            a_bar_t = tf.gather(schedule.alpha_bars, t)
            sqrt_ab = tf.sqrt(a_bar_t)[:, None, None, None]
            sqrt_1m = tf.sqrt(1.0 - a_bar_t)[:, None, None, None]
            t_emb = sinusoidal_embedding(t, DiffusionConfig.TIME_EMB_DIM)
            inp = tf.concat([x_t, x_cond], axis=-1)

            if DiffusionConfig.PRED_TYPE == "v":
                v_pred = model([inp, t_emb], training=False)
                x0_hat = (sqrt_ab * x_t) - (sqrt_1m * v_pred)
                eps_pred = (sqrt_1m * x_t) + (sqrt_ab * v_pred)
            else:
                eps_pred = model([inp, t_emb], training=False)
                x0_hat = (x_t - sqrt_1m * eps_pred) / (sqrt_ab + 1e-6)

            t_prev = tf.constant([max(0, idx-1)], dtype=tf.int32)
            a_bar_prev = tf.gather(schedule.alpha_bars, t_prev)
            sqrt_ab_prev = tf.sqrt(a_bar_prev)[:, None, None, None]
            sqrt_1m_prev = tf.sqrt(1.0 - a_bar_prev)[:, None, None, None]
            x_t = sqrt_ab_prev * x0_hat + sqrt_1m_prev * eps_pred

        x0 = x0_hat[0].numpy().squeeze()
        xb = x_cond[0].numpy().squeeze()
        diff = np.abs(x0 - xb)

        axes[r, 0].imshow(norm01(xb), cmap="gray");  axes[r, 0].set_title("Baseline"); axes[r, 0].axis("off")
        axes[r, 1].imshow(norm01(x0), cmap="gray");  axes[r, 1].set_title("UNet++ Output"); axes[r, 1].axis("off")
        axes[r, 2].imshow(norm01(diff), cmap="hot"); axes[r, 2].set_title("Abs Diff"); axes[r, 2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] 预览图保存到: {save_path}")


# =========================
# 9) 数据探索与测试
# =========================
def explore_dataset():
    print("="*72)
    print("数据集探索")
    print("="*72)
    for dname in Config.DATASETS:
        root = os.path.join(Config.DATA_ROOT, dname)
        if not os.path.exists(root):
            print(f"数据集不存在: {dname}")
            continue
        bdir = os.path.join(root, Config.BASELINE_DIR)
        tdir = os.path.join(root, Config.TARGET_DIR)
        mdir = os.path.join(root, Config.MASK_DIR)
        nb = len(glob.glob(os.path.join(bdir, "*.raw")))
        nt = len(glob.glob(os.path.join(tdir, "*.raw")))
        nm = len(glob.glob(os.path.join(mdir, "*.json")))
        print(f"[{dname}] Baseline: {nb}, Target: {nt}, Mask: {nm}")


def test_loading():
    loader = MARDataLoader(use_mask=False)
    loader.manager.print_stats()
    ds = loader.create_dataset("train", batch_size=2, shuffle=False, repeat=False)
    for i, (xb, yb) in enumerate(ds.take(3)):
        print(f"Batch {i}: x {xb.shape} y {yb.shape}")
        print(f"  x-range [{xb.numpy().min():.4f}, {xb.numpy().max():.4f}]")
        print(f"  y-range [{yb.numpy().min():.4f}, {yb.numpy().max():.4f}]")


# =========================
# 10) CLI
# =========================
def main():
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    parser = argparse.ArgumentParser(description="MAR 基线 (含条件扩散) - 多GPU版本 - UNet++架构(边界加权+远背景一致性)")
    parser.add_argument("--mode", type=str, default="inspect",
                        choices=["inspect", "visualize", "train_diff", "infer_diff", "preview_diff"])
    # 通用
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16, help="全局批次大小(会自动分配到各GPU)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--infer_glob", type=str, default="")
    # 扩散专用
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=2e-2)
    parser.add_argument("--sample_steps", type=int, default=25)
    parser.add_argument("--max_rows", type=int, default=4)
    parser.add_argument("--weights", type=str, default="results/diff_unetpp.weights.h5")
    args = parser.parse_args()

    print("\n" + "="*72)
    print("  金属伪影减少 (MAR) - 基线 (含条件扩散) - 多GPU版本 - UNet++架构(边界加权+远背景一致性) ")
    print("="*72)
    Config.print_config()

    if args.mode == "inspect":
        explore_dataset()
        test_loading()

    elif args.mode == "visualize":
        loader = MARDataLoader(use_mask=True)
        ds = loader.create_dataset("train", batch_size=4, shuffle=True, repeat=False, augment=True)
        visualize_samples(ds, use_mask=True, num=2, save_path=os.path.join(Config.RESULTS_PATH, "samples.png"))

    elif args.mode == "train_diff":
        train_diffusion_mar(epochs=args.epochs,
                            batch_size=args.batch_size,
                            lr=args.lr,
                            timesteps=args.timesteps,
                            beta_start=args.beta_start,
                            beta_end=args.beta_end,
                            export_weights=args.weights)

    elif args.mode == "infer_diff":
        if not args.infer_glob:
            raise SystemExit("--infer_glob 必须提供,如:--infer_glob '/path/to/Baseline/*.raw'")
        files = sorted(glob.glob(args.infer_glob))
        if not files:
            raise SystemExit(f"未匹配到文件: {args.infer_glob}")
        diffusion_infer_folder(weights_path=args.weights,
                               baseline_files=files,
                               timesteps=args.timesteps,
                               beta_start=args.beta_start,
                               beta_end=args.beta_end,
                               sample_steps=args.sample_steps,
                               save_dir=os.path.join(Config.RESULTS_PATH, "infer_diff"))

    elif args.mode == "preview_diff":
        if not args.infer_glob:
            raise SystemExit("--infer_glob 必须提供,如:--infer_glob '/path/to/Baseline/*.raw'")
        save_preview_grid(weights_path=args.weights,
                          infer_glob=args.infer_glob,
                          timesteps=args.timesteps,
                          beta_start=args.beta_start,
                          beta_end=args.beta_end,
                          sample_steps=args.sample_steps,
                          max_rows=args.max_rows,
                          save_path=os.path.join(Config.RESULTS_PATH, "preview_diffusion_unetpp.png"))

    else:
        raise SystemExit("未知模式")

if __name__ == "__main__":
    main()