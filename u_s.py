#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
金属伪影减少 (MAR) - 条件扩散风格基线 (TensorFlow 2.17) - 多卡训练版本 - UNet++ + 轻量Swin融合
================================================================================================
- 保持你原来的数据/训练/推理接口
- 仅在低分辨率层(i=2/3)融合 SwinWindowAttention，控制总参数量 ≈ 10M
- UNet++ 解码密集拼接后先 1×1 压缩通道，再进入 block，显著控参
"""

import os
import re
import glob
import json
import argparse
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Sequence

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
    DATA_ROOT = "/home/siton02/md0/crf/k_data"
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
    x = hard01.astype(np.float32)[None, ..., None]
    k = tf.nn.max_pool2d(x, ksize=ksize, strides=1, padding='SAME')
    return k.numpy()[0, ..., 0]


def _gaussian_kernel(size=9, sigma=2.0):
    ax = np.arange(-size//2 + 1., size//2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    kernel = kernel / (np.sum(kernel) + 1e-8)
    return kernel.astype(np.float32)


def _gaussian_blur_numpy(img: np.ndarray, ksize: int = 9, sigma: float = 2.0) -> np.ndarray:
    ker = _gaussian_kernel(ksize, sigma).astype(np.float32)
    ker = ker[:, :, None, None]
    x = img.astype(np.float32)[None, ..., None]
    y = tf.nn.depthwise_conv2d(x, ker, strides=[1,1,1,1], padding='SAME')
    return y.numpy()[0, ..., 0]


def create_mask_from_json(mask_json: Optional[Dict],
                          shape: Tuple[int, int, int] = None,
                          baseline: Optional[np.ndarray] = None) -> np.ndarray:
    if shape is None:
        shape = Config.IMAGE_SIZE
    H, W, C = shape

    if mask_json is not None and mask_json.get("mask_is_all_zero", False):
        return np.zeros((H, W, C), dtype=np.float32)

    if baseline is not None:
        img = baseline.astype(np.float32).squeeze()
        p = np.percentile(img, 99.8)
        hard = (img >= p).astype(np.float32)
        hard = _dilate_binary_numpy(hard, ksize=5)
        soft = _gaussian_blur_numpy(hard, ksize=9, sigma=2.0)
        soft = (soft - soft.min()) / (soft.max() - soft.min() + 1e-6)
        return soft[..., None].astype(np.float32)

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

        ds = ds.batch(batch_size, drop_remainder=True)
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
# 6) 扩散:时序、嵌入
# =========================
class DiffusionConfig:
    TIMESTEPS = 1000
    BETA_START = 1e-4
    BETA_END = 2e-2
    TIME_EMB_DIM = 128
    PRED_TYPE = "v"
    USE_SE = True
    BASE_WIDTH = 32          # 调低到 32，并配合 1×1 fuse 控参
    SCHEDULE = "cosine"


class DiffusionSchedule:
    def __init__(self, timesteps=DiffusionConfig.TIMESTEPS, beta_start=DiffusionConfig.BETA_START, beta_end=DiffusionConfig.BETA_END):
        betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float32)
        alphas = 1.0 - betas
        alpha_bars = np.cumprod(alphas, axis=0)

        self.timesteps = timesteps
        self.betas = tf.constant(betas, tf.float32)
        self.alphas = tf.constant(alphas, tf.float32)
        self.alpha_bars = tf.constant(alpha_bars, tf.float32)

    def gather(self, x: tf.Tensor, t: tf.Tensor):
        return tf.gather(x, t)


class CosineDiffusionSchedule(DiffusionSchedule):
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
    t = tf.cast(t, tf.float32)[:, None]
    half = dim // 2
    start = tf.math.log(tf.constant(1.0, dtype=tf.float32))
    end   = tf.math.log(tf.constant(10000.0, dtype=tf.float32))
    freqs = tf.exp(tf.linspace(start, end, half))
    args = t * freqs[None, :]
    emb = tf.concat([tf.sin(args), tf.cos(args)], axis=-1)
    if dim % 2 == 1:
        emb = tf.pad(emb, [[0, 0], [0, 1]])
    return emb


def time_mlp(t_emb: tf.Tensor, out_dim: int, name: str):
    x = tf.keras.layers.Dense(out_dim, activation='swish', name=f"{name}_fc1")(t_emb)
    x = tf.keras.layers.Dense(out_dim, activation=None, name=f"{name}_fc2")(x)
    return x


def add_time_cond(x: tf.Tensor, t_emb_proj: tf.Tensor):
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


# =========================
# 6.1) 轻量 Swin 模块
# =========================
class WindowAttention(tf.keras.layers.Layer):
    """简化版窗口注意力（带相对位置偏置），输入 [BnW, N, C]"""
    def __init__(self, dim, window_size=8, num_heads=4, name=None):
        super().__init__(name=name)
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # 相对位置偏置表
        self.num_relative = (2 * window_size - 1) * (2 * window_size - 1)
        self.rel_pos_bias = self.add_weight(
            name=f"{self.name}_rel_pos_bias",
            shape=(self.num_relative, num_heads),
            initializer="zeros",
            trainable=True,
        )
        # 预先计算 index
        coords_h = tf.range(window_size)
        coords_w = tf.range(window_size)
        coords = tf.stack(tf.meshgrid(coords_h, coords_w, indexing="ij"))  # [2, Ws, Ws]
        coords_flat = tf.reshape(coords, [2, -1])  # [2, N]
        rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # [2, N, N]
        rel_coords = tf.transpose(rel_coords, [1, 2, 0])  # [N, N, 2]
        rel_coords = rel_coords + tf.constant([window_size - 1, window_size - 1], dtype=tf.int32)
        rel_coords = rel_coords[:, :, 0] * (2 * window_size - 1) + rel_coords[:, :, 1]
        self.rel_pos_index = tf.Variable(
            initial_value=tf.cast(rel_coords, tf.int32),
            trainable=False,
            name=f"{self.name}_rel_pos_index"
        )

        self.qkv = tf.keras.layers.Dense(3 * dim, use_bias=True, name=f"{self.name}_qkv")
        self.proj = tf.keras.layers.Dense(dim, use_bias=True, name=f"{self.name}_proj")

    def call(self, x):
        # x: [BnW, N, C]
        BnW = tf.shape(x)[0]
        N = tf.shape(x)[1]

        qkv = self.qkv(x)  # [BnW, N, 3C]
        qkv = tf.reshape(qkv, [BnW, N, 3, self.num_heads, self.head_dim])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])  # [3, BnW, heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = tf.matmul(q, k, transpose_b=True) * self.scale  # [BnW, heads, N, N]

        # 相对位置偏置
        rel = tf.gather(self.rel_pos_bias, tf.reshape(self.rel_pos_index, [-1]))  # [N*N, heads]
        rel = tf.reshape(rel, [N, N, self.num_heads])
        rel = tf.transpose(rel, [2, 0, 1])  # [heads, N, N]
        attn = attn + rel[None, ...]        # [BnW, heads, N, N]

        attn = tf.nn.softmax(attn, axis=-1)
        out = tf.matmul(attn, v)  # [BnW, heads, N, head_dim]
        out = tf.transpose(out, [0, 2, 1, 3])  # [BnW, N, heads, head_dim]
        out = tf.reshape(out, [BnW, N, self.num_heads * self.head_dim])  # [BnW, N, C]
        out = self.proj(out)
        return out


class SwinBlock2D(tf.keras.layers.Layer):
    """单个 Swin2D block（可移位窗口），输入 [B,H,W,C]"""
    def __init__(self, dim, window_size=8, num_heads=4, mlp_ratio=2.0, shift_size=0, name=None):
        super().__init__(name=name)
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.shift_size = shift_size

        self.ln1 = tf.keras.layers.LayerNormalization(epsilon=1e-6, name=f"{self.name}_ln1")
        self.attn = WindowAttention(dim, window_size=window_size, num_heads=num_heads, name=f"{self.name}_attn")
        self.ln2 = tf.keras.layers.LayerNormalization(epsilon=1e-6, name=f"{self.name}_ln2")
        self.mlp_fc1 = tf.keras.layers.Dense(int(dim * mlp_ratio), activation="gelu", name=f"{self.name}_mlp1")
        self.mlp_fc2 = tf.keras.layers.Dense(dim, activation=None, name=f"{self.name}_mlp2")

    def _partition(self, x):
        # x: [B,H,W,C]
        B = tf.shape(x)[0]
        H = tf.shape(x)[1]; W = tf.shape(x)[2]; C = tf.shape(x)[3]
        ws = self.window_size

        pad_b = (ws - (H % ws)) % ws
        pad_r = (ws - (W % ws)) % ws
        x = tf.pad(x, [[0,0],[0,pad_b],[0,pad_r],[0,0]])

        Hp = H + pad_b
        Wp = W + pad_r

        if self.shift_size > 0:
            x = tf.roll(x, shift=[-self.shift_size, -self.shift_size], axis=[1,2])

        x = tf.reshape(x, [B, Hp // ws, ws, Wp // ws, ws, C])
        x = tf.transpose(x, [0,1,3,2,4,5])           # [B, nH, nW, ws, ws, C]
        windows = tf.reshape(x, [-1, ws * ws, C])    # [BnW, N, C]
        return windows, (B, H, W, C, Hp, Wp)

    def _reverse(self, windows, ctx):
        B, H, W, C, Hp, Wp = ctx
        ws = self.window_size
        x = tf.reshape(windows, [B, Hp // ws, Wp // ws, ws, ws, C])
        x = tf.transpose(x, [0,1,3,2,4,5])  # [B, nH, ws, nW, ws, C]
        x = tf.reshape(x, [B, Hp, Wp, C])

        if self.shift_size > 0:
            x = tf.roll(x, shift=[self.shift_size, self.shift_size], axis=[1,2])

        x = x[:, :H, :W, :]
        return x

    def call(self, x):
        shortcut = x
        x = self.ln1(x)

        windows, ctx = self._partition(x)            # [BnW, N, C]
        windows = self.attn(windows)                 # [BnW, N, C]
        x = self._reverse(windows, ctx)              # [B,H,W,C]

        x = shortcut + x

        y = self.ln2(x)
        y = self.mlp_fc1(y)
        y = self.mlp_fc2(y)
        x = x + y
        return x


def hybrid_block(x, filters, name, use_se=False,
                 use_swin=False, window_size=8, num_heads=4, mlp_ratio=2.0, shift=False):
    """卷积残差块 + （可选）Swin 注意力"""
    x = conv_block(x, filters, name, use_se=use_se)
    if use_swin:
        x = SwinBlock2D(dim=filters,
                        window_size=window_size,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        shift_size=(window_size // 2 if shift else 0),
                        name=f"{name}_swin")(x)
    return x


# =========================
# 6.2) UNet++ 主干（融合 Swin）
# =========================
def build_diffusion_unetpp(input_shape: Tuple[int, int, int] = None,
                           time_emb_dim: int = DiffusionConfig.TIME_EMB_DIM,
                           base_width: int = DiffusionConfig.BASE_WIDTH,
                           use_se: bool = DiffusionConfig.USE_SE,
                           depth: int = 4,
                           use_swin_levels: Sequence[int] = (2, 3),
                           swin_window_size: int = 8,
                           swin_mlp_ratio: float = 2.0) -> tf.keras.Model:
    """
    - 在 use_swin_levels 指定的尺度(i层)融合 Swin（仅 1 个 block / 处）
    - 解码端密集拼接后先 1×1 Conv 压到 filters，再进 block（控参关键）
    """
    if input_shape is None:
        input_shape = Config.IMAGE_SIZE  # (H,W,1)

    bw = base_width
    in_img = tf.keras.Input(shape=(input_shape[0], input_shape[1], 2), name="xt_and_baseline")
    t_in = tf.keras.Input(shape=(time_emb_dim,), name="t_emb")

    nodes = [[None for _ in range(depth - i)] for i in range(depth)]

    # ==================== 编码器 (j=0 列) ====================
    nodes[0][0] = hybrid_block(in_img, bw, "enc_X00", use_se=use_se,
                               use_swin=(0 in use_swin_levels),
                               window_size=swin_window_size,
                               num_heads=max(2, min(8, bw // 32)),
                               mlp_ratio=swin_mlp_ratio, shift=False)
    tproj = time_mlp(t_in, bw, "t_X00")
    nodes[0][0] = add_time_cond(nodes[0][0], tproj)

    for i in range(1, depth):
        filters = bw * (2 ** i)
        down = tf.keras.layers.MaxPooling2D(name=f"pool_X{i-1}0")(nodes[i-1][0])
        nodes[i][0] = hybrid_block(down, filters, f"enc_X{i}0", use_se=use_se,
                                   use_swin=(i in use_swin_levels),
                                   window_size=swin_window_size,
                                   num_heads=max(2, min(8, filters // 32)),
                                   mlp_ratio=swin_mlp_ratio, shift=(i % 2 == 1))
        tproj = time_mlp(t_in, filters, f"t_X{i}0")
        nodes[i][0] = add_time_cond(nodes[i][0], tproj)

    # ==================== 嵌套解码器 (j>0) ====================
    for j in range(1, depth):
        for i in range(depth - j):
            filters = bw * (2 ** i)
            up = tf.keras.layers.UpSampling2D(name=f"up_X{i}{j}")(nodes[i+1][j-1])
            up = tf.keras.layers.Conv2D(filters, 2, padding="same",
                                        activation="swish", name=f"upconv_X{i}{j}")(up)

            # 密集跳连
            skip_connections = [nodes[i][k] for k in range(j)]
            skip_connections.append(up)
            concat = tf.keras.layers.Concatenate(name=f"concat_X{i}{j}")(skip_connections)

            # 关键：先 1×1 压到 filters 控参
            fused = tf.keras.layers.Conv2D(filters, 1, padding="same", name=f"fuse_X{i}{j}")(concat)

            nodes[i][j] = hybrid_block(
                fused, filters, f"dec_X{i}{j}", use_se=use_se,
                use_swin=(i in use_swin_levels),
                window_size=swin_window_size,
                num_heads=max(2, min(8, filters // 32)),
                mlp_ratio=swin_mlp_ratio, shift=(j % 2 == 1)
            )
            tproj = time_mlp(t_in, filters, f"t_X{i}{j}")
            nodes[i][j] = add_time_cond(nodes[i][j], tproj)

    out = tf.keras.layers.Conv2D(1, 1, padding="same", activation="linear", name="out")(nodes[0][depth-1])
    model = tf.keras.Model(inputs=[in_img, t_in], outputs=out, name="DiffusionUNetPlusPlus_MAR_SwinLite")
    return model


# =========================
# 7) 训练封装(扩散目标 + 掩码先验损失)
# =========================
class PriorLossWeights:
    W_IN = 4.0
    W_BG = 1.0
    LAMBDA_BG_RES = 0.1
    EDGE_RADIUS = 7
    MARGIN_RADIUS = 9
    EDGE_BOOST = 3.0
    EPS = 1e-6


def _ensure_mask01(mask):
    mask = tf.cast(mask, tf.float32)
    mmax = tf.reduce_max(mask)
    mask = tf.where(mmax > 1.0, mask / (mmax + 1e-6), mask)
    return tf.clip_by_value(mask, 0.0, 1.0)


class DiffusionMARTrainer(tf.keras.Model):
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
        self.pred_type = pred_type

        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.var_mae = tf.keras.metrics.Mean(name="eps_mae")
        self.mae_in = tf.keras.metrics.Mean(name="mae_in")
        self.mae_bg = tf.keras.metrics.Mean(name="mae_bg")

    @property
    def metrics(self):
        return [self.loss_tracker, self.var_mae, self.mae_in, self.mae_bg]

    def call(self, inputs, training=False):
        if isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            xt_and_x, t_emb = inputs
            return self.base([xt_and_x, t_emb], training=training)
        else:
            raise ValueError(
                "DiffusionMARTrainer.call() requires (xt_and_x, t_emb)."
            )

    @staticmethod
    def _maxpool01(x, k):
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
        dil = cls._dilate01(m01, radius)
        ero = cls._erode01(m01, radius)
        band = tf.nn.relu(dil - ero)
        maxv = tf.reduce_max(band, axis=[1,2,3], keepdims=True)
        band = tf.where(maxv > 0, band / (maxv + PriorLossWeights.EPS), band)
        return tf.clip_by_value(band, 0.0, 1.0)

    @classmethod
    def _far_background01(cls, m01, margin_radius):
        near = cls._dilate01(m01, margin_radius)
        far_bg = 1.0 - near
        return tf.clip_by_value(far_bg, 0.0, 1.0)

    @classmethod
    def _build_weight_maps(cls, m01):
        band = cls._edge_band01(m01, PriorLossWeights.EDGE_RADIUS)
        w_bg_part = PriorLossWeights.W_BG * (1.0 - m01)
        w_in_part = PriorLossWeights.W_IN * m01
        w_edge_boost = PriorLossWeights.EDGE_BOOST * band * m01
        w_var_map = w_bg_part + w_in_part + w_edge_boost
        mean_w = tf.reduce_mean(w_var_map, axis=[1,2,3], keepdims=True)
        w_var_map = tf.where(mean_w > 0, w_var_map / (mean_w + PriorLossWeights.EPS), w_var_map)
        far_bg = cls._far_background01(m01, PriorLossWeights.MARGIN_RADIUS)
        return w_var_map, far_bg

    def _add_noise(self, y_true: tf.Tensor, t: tf.Tensor, eps: tf.Tensor):
        a_bar_t = self.schedule.gather(self.schedule.alpha_bars, t)
        a_bar_t = a_bar_t[:, None, None, None]
        sqrt_ab = tf.sqrt(a_bar_t)
        sqrt_1m = tf.sqrt(1.0 - a_bar_t)
        x_t = sqrt_ab * y_true + sqrt_1m * eps
        return x_t

    def train_step(self, data):
        x, y, m = data
        B = tf.shape(x)[0]
        m01 = _ensure_mask01(m)

        t = tf.random.uniform([B], 0, self.schedule.timesteps, dtype=tf.int32)
        eps = tf.random.normal(tf.shape(y), dtype=tf.float32)
        x_t = self._add_noise(y, t, eps)

        w_var_map, far_bg = self._build_weight_maps(m01)

        with tf.GradientTape() as tape:
            t_emb = sinusoidal_embedding(t, self.base.input[1].shape[-1])
            xt_and_x = tf.concat([x_t, x], axis=-1)
            pred_var = self.base([xt_and_x, t_emb], training=True)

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

        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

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
    strategy = tf.distribute.MirroredStrategy()
    num_devices = strategy.num_replicas_in_sync
    print(f"[INFO] 检测到 {num_devices} 个设备")

    global_batch = batch_size
    if global_batch % num_devices != 0:
        adjusted_batch = (global_batch // num_devices) * num_devices
        print(f"[WARNING] batch_size={global_batch} 不能被设备数 {num_devices} 整除，自动调整为 {adjusted_batch}")
        global_batch = adjusted_batch
    per_replica_batch = global_batch // num_devices
    print(f"[INFO] 全局 batch_size={global_batch}, 每个副本 batch_size={per_replica_batch}")
    if per_replica_batch < 1:
        raise ValueError(f"每个副本的 batch_size={per_replica_batch} 太小")

    with strategy.scope():
        schedule = CosineDiffusionSchedule(timesteps) if DiffusionConfig.SCHEDULE == "cosine" \
                   else DiffusionSchedule(timesteps, beta_start, beta_end)

        base = build_diffusion_unetpp(
            Config.IMAGE_SIZE, DiffusionConfig.TIME_EMB_DIM,
            base_width=DiffusionConfig.BASE_WIDTH,
            use_se=DiffusionConfig.USE_SE,
            depth=4,
            use_swin_levels=(2,3),
            swin_window_size=8,
            swin_mlp_ratio=2.0
        )

        print("[INFO] UNet++(SwinLite) 模型架构:")
        base.summary()
        print(f"[INFO] 参数总数: {base.count_params():,}")

        wrapper = DiffusionMARTrainer(base, schedule, pred_type=DiffusionConfig.PRED_TYPE)

        print("[INFO] 手动构建模型...")
        try:
            dummy_xt_and_x = tf.zeros((per_replica_batch, Config.IMAGE_HEIGHT, Config.IMAGE_WIDTH, 2), dtype=tf.float32)
            dummy_t_emb = tf.zeros((per_replica_batch, DiffusionConfig.TIME_EMB_DIM), dtype=tf.float32)
            _ = wrapper([dummy_xt_and_x, dummy_t_emb], training=False)
            print(f"[INFO] 模型构建完成, built={wrapper.built}")
        except Exception as e:
            print(f"[WARNING] 手动构建失败: {e}")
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

    train_ds = loader.create_dataset("train", batch_size=global_batch,
                                     shuffle=True, repeat=True, augment=True)
    val_ds   = loader.create_dataset("val",   batch_size=global_batch,
                                     shuffle=False, repeat=True, augment=False)

    steps_train = loader.steps_per_epoch("train", global_batch)
    steps_val   = loader.steps_per_epoch("val",   global_batch)

    print(f"[INFO] 训练步数/epoch: {steps_train}")
    print(f"[INFO] 验证步数/epoch: {steps_val}")
    print(f"[INFO] 训练样本数: {len(loader.manager.get('train'))}")
    print(f"[INFO] 验证样本数: {len(loader.manager.get('val'))}")
    print(f"[INFO] 由于使用 drop_remainder=True，不完整的批次将被丢弃")

    os.makedirs(Config.RESULTS_PATH, exist_ok=True)
    ckpt_cb = tf.keras.callbacks.ModelCheckpoint(
        export_weights, save_weights_only=True, save_best_only=True, monitor="val_loss")
    csv_cb = tf.keras.callbacks.CSVLogger(os.path.join(Config.RESULTS_PATH, "train_log_unetpp_swinlite.csv"))

    print("\n" + "="*72)
    print("开始训练 UNet++(SwinLite) 扩散模型")
    print("="*72)
    wrapper.fit(train_ds, epochs=epochs, steps_per_epoch=steps_train,
                validation_data=val_ds, validation_steps=steps_val,
                callbacks=[ckpt_cb, csv_cb], verbose=1)

    print(f"[OK] 训练完成,权重已保存: {export_weights}")


def ddim_steps_indices(total_steps: int, sample_steps: int) -> List[int]:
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
    os.makedirs(save_dir, exist_ok=True)
    schedule = CosineDiffusionSchedule(timesteps) if DiffusionConfig.SCHEDULE == "cosine" \
               else DiffusionSchedule(timesteps, beta_start, beta_end)
    model = build_diffusion_unetpp(Config.IMAGE_SIZE, DiffusionConfig.TIME_EMB_DIM,
                                   base_width=DiffusionConfig.BASE_WIDTH,
                                   use_se=DiffusionConfig.USE_SE,
                                   depth=4,
                                   use_swin_levels=(2,3),
                                   swin_window_size=8,
                                   swin_mlp_ratio=2.0)
    model.load_weights(weights_path)

    T = schedule.timesteps
    idxs = ddim_steps_indices(T, sample_steps)
    print(f"[INFO] DDIM 采样步数: {len(idxs)}, 索引示例: {idxs[:5]}...")

    for fp in baseline_files:
        print(f"[推理] {os.path.basename(fp)}")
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

        y_hat = x0_hat[0].numpy()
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
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    files = sorted(glob.glob(infer_glob))[:max_rows]
    if not files:
        raise ValueError(f"未匹配到文件: {infer_glob}")

    schedule = CosineDiffusionSchedule(timesteps) if DiffusionConfig.SCHEDULE == "cosine" \
               else DiffusionSchedule(timesteps, beta_start, beta_end)
    model = build_diffusion_unetpp(Config.IMAGE_SIZE, DiffusionConfig.TIME_EMB_DIM,
                                   base_width=DiffusionConfig.BASE_WIDTH,
                                   use_se=DiffusionConfig.USE_SE,
                                   depth=4,
                                   use_swin_levels=(2,3),
                                   swin_window_size=8,
                                   swin_mlp_ratio=2.0)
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
        axes[r, 1].imshow(norm01(x0), cmap="gray");  axes[r, 1].set_title("UNet++(SwinLite) Output"); axes[r, 1].axis("off")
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
    parser = argparse.ArgumentParser(description="MAR 基线(扩散) - 多GPU - UNet++(SwinLite)")
    parser.add_argument("--mode", type=str, default="inspect",
                        choices=["inspect", "visualize", "train_diff", "infer_diff", "preview_diff"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16, help="全局批次大小")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--infer_glob", type=str, default="")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=2e-2)
    parser.add_argument("--sample_steps", type=int, default=25)
    parser.add_argument("--max_rows", type=int, default=4)
    parser.add_argument("--weights", type=str, default="results/diff_unetpp.weights.h5")
    args = parser.parse_args()

    print("\n" + "="*72)
    print("  金属伪影减少 (MAR) - 扩散 - 多GPU - UNet++(SwinLite, 边界加权+远背景一致性) ")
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
