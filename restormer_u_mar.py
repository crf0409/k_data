#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
金属伪影减少 (MAR) - 条件扩散 - Restormer-U - 显存优化 + NaN 防护版
============================================================================
关键修复点：
  • 混合精度自定义 train_step 正确接入 LossScale（避免梯度缩放不当导致 NaN）
  • LayerNormalization 与注意力 softmax 计算统一在 float32 中完成（避免 fp16 下溢/上溢）
  • 注意力(QK^T) 在 float32 中计算，softmax 前后保持数值稳定
  • 数据管道加入 sanitize：替换 NaN/Inf，裁剪极端值
  • 背景/边带权重全为 float32，统一数值域
  • 梯度裁剪 + 非有限梯度置零
  • 提供 --no_mixed_precision 以便快速定位是否为精度问题
"""

import os, re, glob, json, argparse
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# 固定随机种子
tf.random.set_seed(42)
np.random.seed(42)

# =========================
# 1) 优化配置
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
    BATCH_SIZE      = 1
    SHUFFLE_BUFFER  = 1000

    AUTOTUNE      = tf.data.AUTOTUNE
    PREFETCH_SIZE = tf.data.AUTOTUNE

    RESULTS_PATH = "results"

    DTYPE    = tf.float32
    NP_DTYPE = np.float32

    # 数据值域安全阈（原始 RAW 若出现异常大值，避免扩散噪声叠加后溢出）
    CLIP_MIN = -1e4
    CLIP_MAX =  1e4

    @classmethod
    def print_config(cls):
        print("="*72)
        print("当前配置 (显存优化 + NaN 防护版)")
        print("="*72)
        for k, v in cls.__dict__.items():
            if not k.startswith("_") and not callable(v):
                print(f"  {k}: {v}")
        print("="*72)

# =========================
# 2) IO 与工具
# =========================

def _infer_shape_from_name(basename: str) -> Tuple[int, int, int]:
    m = re.search(r'_(\d+)x(\d+)(?:x(\d+))?\.raw$', basename)
    if m:
        w = int(m.group(1)); h = int(m.group(2))
        c = int(m.group(3)) if m.group(3) else 1
        return (h, w, c)
    return Config.IMAGE_SIZE

def read_raw_file(filepath: str, shape=None, dtype='float32', auto_resize=True) -> np.ndarray:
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
    data = data[:total].reshape(rows, cols, ch)
    if auto_resize and (rows != Config.IMAGE_HEIGHT or cols != Config.IMAGE_WIDTH):
        t = tf.constant(data, dtype=tf.float32)
        t = tf.image.resize(t, [Config.IMAGE_HEIGHT, Config.IMAGE_WIDTH], method='bilinear')
        data = t.numpy()
    # 基础裁剪，防止极端异常值
    data = np.clip(data, Config.CLIP_MIN, Config.CLIP_MAX)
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

def create_mask_from_json(mask_json: Optional[Dict], shape=None, baseline: Optional[np.ndarray] = None) -> np.ndarray:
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
# 3) 数据集
# =========================
class DatasetManager:
    def __init__(self, data_root=None, dataset_names=None):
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

    def get(self, mode="all", split=None) -> List[Dict]:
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

class MARDataLoader:
    def __init__(self, data_root=None, dataset_names=None, use_mask=False):
        self.data_root = data_root or Config.DATA_ROOT
        self.dataset_names = dataset_names or Config.DATASETS
        self.use_mask = use_mask
        self.manager = DatasetManager(self.data_root, self.dataset_names)

    def _load_one(self, meta: Dict):
        x = read_raw_file(meta["baseline"]).astype(np.float32)
        y = read_raw_file(meta["target"]).astype(np.float32)
        if self.use_mask:
            j = read_json_mask(meta["mask"]) if meta["mask"] else None
            m = create_mask_from_json(j, shape=Config.IMAGE_SIZE, baseline=x).astype(np.float32)
            return x, y, m
        else:
            return x, y

    def _gen(self, samples: List[Dict]):
        for s in samples:
            try:
                yield self._load_one(s)
            except Exception as e:
                print(f"[WARN] 加载失败 {s['name']}: {e}")

    @staticmethod
    def _sanitize(*args):
        out = []
        for t in args:
            t = tf.convert_to_tensor(t, dtype=tf.float32)
            t = tf.clip_by_value(t, Config.CLIP_MIN, Config.CLIP_MAX)
            finite = tf.math.is_finite(t)
            t = tf.where(finite, t, tf.zeros_like(t))
            out.append(t)
        return tuple(out) if len(out) > 1 else out[0]

    def create_dataset(self, mode="train", batch_size=None, shuffle=True, repeat=True,
                       augment=False, drop_remainder=True) -> tf.data.Dataset:
        batch_size = batch_size or Config.BATCH_SIZE
        samples = self.manager.get(mode=mode)
        if self.use_mask:
            out_sig = (tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE),
                       tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE),
                       tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE))
        else:
            out_sig = (tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE),
                       tf.TensorSpec(Config.IMAGE_SIZE, dtype=Config.DTYPE))
        ds = tf.data.Dataset.from_generator(lambda: self._gen(samples), output_signature=out_sig)
        # 数据清洗（首要 NaN/Inf 防护）
        ds = ds.map(MARDataLoader._sanitize, num_parallel_calls=Config.AUTOTUNE)
        if shuffle:
            ds = ds.shuffle(buffer_size=min(Config.SHUFFLE_BUFFER, len(samples)),
                            seed=Config.RANDOM_SEED)
        if augment and mode == "train":
            ds = ds.map(self._augment, num_parallel_calls=Config.AUTOTUNE)
        ds = ds.batch(batch_size, drop_remainder=drop_remainder)
        if repeat:
            ds = ds.repeat()
        ds = ds.prefetch(Config.PREFETCH_SIZE)
        return ds

    def _augment(self, *args):
        if self.use_mask: x, y, m = args
        else: x, y = args; m = None
        do_lr = tf.random.uniform(()) > 0.5
        x = tf.cond(do_lr, lambda: tf.image.flip_left_right(x), lambda: x)
        y = tf.cond(do_lr, lambda: tf.image.flip_left_right(y), lambda: y)
        if m is not None: m = tf.cond(do_lr, lambda: tf.image.flip_left_right(m), lambda: m)
        do_ud = tf.random.uniform(()) > 0.5
        x = tf.cond(do_ud, lambda: tf.image.flip_up_down(x), lambda: x)
        y = tf.cond(do_ud, lambda: tf.image.flip_up_down(y), lambda: y)
        if m is not None: m = tf.cond(do_ud, lambda: tf.image.flip_up_down(m), lambda: m)
        k = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
        x = tf.image.rot90(x, k); y = tf.image.rot90(y, k)
        if m is not None: m = tf.image.rot90(m, k)
        return (x, y, m) if self.use_mask else (x, y)

    def steps_per_epoch(self, mode: str, batch_size: Optional[int] = None, drop_remainder=True) -> int:
        import math
        batch_size = batch_size or Config.BATCH_SIZE
        n = len(self.manager.get(mode=mode))
        if drop_remainder:
            steps = n // batch_size
        else:
            steps = math.ceil(n / batch_size) if n > 0 else 0
        return steps

def visualize_samples(dataset: tf.data.Dataset, use_mask=False, num=4, save_path=None):
    for batch in dataset.take(1):
        if use_mask: xb, yb, mb = batch
        else: xb, yb = batch; mb = None
        n = min(num, xb.shape[0])
        cols = 4 if use_mask else 3
        fig, axes = plt.subplots(n, cols, figsize=(4*cols, 4*n))
        axes = np.atleast_2d(axes)
        for i in range(n):
            x = xb[i].numpy().squeeze(); y = yb[i].numpy().squeeze()
            diff = np.abs(x - y)
            axes[i,0].imshow(x, cmap="gray"); axes[i,0].set_title("Baseline"); axes[i,0].axis("off")
            axes[i,1].imshow(y, cmap="gray"); axes[i,1].set_title("Target");   axes[i,1].axis("off")
            axes[i,2].imshow(diff, cmap="hot"); axes[i,2].set_title("Diff");     axes[i,2].axis("off")
            if use_mask:
                m = mb[i].numpy().squeeze()
                axes[i,3].imshow(m, cmap="gray"); axes[i,3].set_title("Mask"); axes[i,3].axis("off")
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[INFO] 样本可视化已保存: {save_path}")
        plt.close()

# =========================
# 4) 扩散配置
# =========================
class DiffusionConfig:
    TIMESTEPS = 1000
    BETA_START = 1e-4
    BETA_END = 2e-2
    TIME_EMB_DIM = 128
    PRED_TYPE = "v"  # "v" 或 "eps"

    BASE_WIDTH = 32
    SCHEDULE = "cosine"
    RESTORMER_DEPTH = 3
    RESTORMER_BLOCKS = 1
    NUM_HEADS = 4
    WINDOW_SIZE = 8
    FFN_EXPAND = 2

    USE_MIXED_PRECISION = True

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
        emb = tf.pad(emb, [[0,0],[0,1]])
    return emb

def time_mlp(t_emb: tf.Tensor, out_dim: int, name: str):
    x = tf.keras.layers.Dense(out_dim, activation=None, name=f"{name}_fc1")(t_emb)
    x = tf.keras.layers.Dense(out_dim, activation=None, name=f"{name}_fc2")(x)
    return x

def add_time_cond(x: tf.Tensor, t_emb_proj: tf.Tensor):
    t_proj = tf.keras.layers.Reshape((1,1,-1))(t_emb_proj)
    return tf.keras.layers.Add()([x, t_proj])

# =========================
# 5) Restormer 模块（数值稳定）
# =========================

def _window_partition(x, window_size):
    B, H, W, C = tf.unstack(tf.shape(x))
    ws = window_size
    pad_h = (ws - (H % ws)) % ws
    pad_w = (ws - (W % ws)) % ws
    x = tf.pad(x, [[0,0],[0,pad_h],[0,pad_w],[0,0]])
    Hp, Wp = H + pad_h, W + pad_w
    x = tf.reshape(x, [B, Hp//ws, ws, Wp//ws, ws, C])
    x = tf.transpose(x, [0,1,3,2,4,5])
    x = tf.reshape(x, [-1, ws, ws, C])
    return x, Hp, Wp, pad_h, pad_w

def _window_reverse(x_win, window_size, Hp, Wp, B):
    ws = window_size
    nH = Hp // ws; nW = Wp // ws
    x = tf.reshape(x_win, [B, nH, nW, ws, ws, -1])
    x = tf.transpose(x, [0,1,3,2,4,5])
    x = tf.reshape(x, [B, Hp, Wp, -1])
    return x

class MDTA(tf.keras.layers.Layer):
    """窗口多头注意力：QK^T + softmax 在 float32 计算，避免 fp16 溢出"""
    def __init__(self, dim, num_heads=4, window_size=8, name=None):
        super().__init__(name=name)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = max(1, window_size)
        self.qkv = tf.keras.layers.Conv2D(3*dim, 1, padding='same', name=f"{name}_qkv")
        self.dw = tf.keras.layers.DepthwiseConv2D(3, padding='same', name=f"{name}_dw")
        self.proj = tf.keras.layers.Conv2D(dim, 1, padding='same', name=f"{name}_proj")

    def call(self, x):
        x_win, Hp, Wp, _, _ = _window_partition(x, self.window_size)
        out_win = self._attn_one(x_win)
        out = _window_reverse(out_win, self.window_size, Hp, Wp, tf.shape(x)[0])
        out = out[:, :tf.shape(x)[1], :tf.shape(x)[2], :]
        return out

    def _attn_one(self, x):
        dtype_in = x.dtype
        B, H, W, C = tf.unstack(tf.shape(x))
        qkv = self.qkv(x)
        # 在 float32 中进行 depthwise + QK^T + softmax
        qkv = tf.cast(qkv, tf.float32)
        qkv = self.dw(qkv)
        q, k, v = tf.split(qkv, 3, axis=-1)
        head_dim = tf.shape(q)[-1] // self.num_heads

        def to_seq(t):
            t = tf.reshape(t, [B, H*W, self.num_heads, head_dim])
            return tf.transpose(t, [0,2,1,3])

        qh, kh, vh = map(to_seq, (q, k, v))
        scale = tf.math.rsqrt(tf.cast(head_dim, tf.float32))
        attn = tf.matmul(qh * scale, kh, transpose_b=True)
        attn = tf.nn.softmax(attn, axis=-1)
        out = tf.matmul(attn, vh)
        out = tf.transpose(out, [0,2,1,3])
        out = tf.reshape(out, [B, H, W, self.dim])
        out = tf.cast(out, dtype_in)
        out = self.proj(out)
        return out

class GDFN(tf.keras.layers.Layer):
    def __init__(self, dim, expand=2, name=None):
        super().__init__(name=name)
        hidden = dim * expand
        self.pw1 = tf.keras.layers.Conv2D(hidden*2, 1, padding='same', name=f"{name}_pw1")
        self.dw  = tf.keras.layers.DepthwiseConv2D(3, padding='same', name=f"{name}_dw")
        self.pw2 = tf.keras.layers.Conv2D(dim, 1, padding='same', name=f"{name}_pw2")

    def call(self, x):
        u = self.pw1(x)
        u = self.dw(tf.cast(u, tf.float32))  # 在 float32 做逐通道卷积更稳
        u = tf.cast(u, x.dtype)
        u1, u2 = tf.split(u, 2, axis=-1)
        u = u1 * tf.nn.gelu(u2)
        return self.pw2(u)

class RestormerBlock(tf.keras.layers.Layer):
    def __init__(self, dim, num_heads=4, window_size=8, ffn_expand=2, name=None):
        super().__init__(name=name)
        # LayerNorm 在 float32 计算以稳定方差估计
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6, dtype='float32', name=f"{name}_ln1")
        self.attn  = MDTA(dim, num_heads=num_heads, window_size=window_size, name=f"{name}_mdta")
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6, dtype='float32', name=f"{name}_ln2")
        self.ffn   = GDFN(dim, expand=ffn_expand, name=f"{name}_gdfn")

    def call(self, x):
        y = self.norm1(tf.cast(x, tf.float32))
        y = tf.cast(y, x.dtype)
        y = self.attn(y)
        x = x + y
        y = self.norm2(tf.cast(x, tf.float32))
        y = tf.cast(y, x.dtype)
        y = self.ffn(y)
        x = x + y
        return x

# =========================
# 6) Restormer-U 构建
# =========================

def build_diffusion_restormer(input_shape: Tuple[int,int,int] = None,
                              time_emb_dim: int = DiffusionConfig.TIME_EMB_DIM,
                              base_width: int = DiffusionConfig.BASE_WIDTH,
                              depth: int = DiffusionConfig.RESTORMER_DEPTH,
                              blocks_per_stage: int = DiffusionConfig.RESTORMER_BLOCKS,
                              num_heads: int = DiffusionConfig.NUM_HEADS,
                              window_size: int = DiffusionConfig.WINDOW_SIZE,
                              ffn_expand: int = DiffusionConfig.FFN_EXPAND) -> tf.keras.Model:
    if input_shape is None:
        input_shape = Config.IMAGE_SIZE
    bw = base_width
    inp = tf.keras.Input(shape=(input_shape[0], input_shape[1], 2), name="xt_and_baseline")
    t_in = tf.keras.Input(shape=(time_emb_dim,), name="t_emb")

    # 编码器
    enc_feats = []
    x = tf.keras.layers.Conv2D(bw, 3, padding='same', name="enc_init")(inp)
    x = add_time_cond(x, time_mlp(t_in, bw, "t_enc_init"))
    for i in range(blocks_per_stage):
        x = RestormerBlock(bw, num_heads=num_heads, window_size=window_size,
                           ffn_expand=ffn_expand, name=f"enc_{0}_{i}")(x)
    enc_feats.append(x)

    for d in range(1, depth):
        c = bw * (2 ** d)
        x = tf.keras.layers.Conv2D(c, 3, strides=2, padding='same', name=f"down_{d}")(x)
        x = add_time_cond(x, time_mlp(t_in, c, f"t_down_{d}"))
        for i in range(blocks_per_stage):
            x = RestormerBlock(c, num_heads=num_heads, window_size=window_size,
                               ffn_expand=ffn_expand, name=f"enc_{d}_{i}")(x)
        enc_feats.append(x)

    # 瓶颈
    c = bw * (2 ** depth)
    x = tf.keras.layers.Conv2D(c, 3, strides=2, padding='same', name="bottleneck_down")(x)
    x = add_time_cond(x, time_mlp(t_in, c, "t_bottleneck"))
    for i in range(max(1, blocks_per_stage)):
        x = RestormerBlock(c, num_heads=num_heads, window_size=window_size,
                           ffn_expand=ffn_expand, name=f"bot_{i}")(x)

    # 解码器
    for d in range(depth-1, -1, -1):
        c2 = bw * (2 ** d)
        x = tf.keras.layers.UpSampling2D(2, interpolation='bilinear', name=f"up_{d}")(x)
        x = tf.keras.layers.Conv2D(c2, 3, padding='same', name=f"upconv_{d}")(x)
        skip = enc_feats[d]
        x = tf.keras.layers.Concatenate(name=f"concat_{d}")([x, skip])
        x = tf.keras.layers.Conv2D(c2, 1, padding='same', name=f"reduce_{d}")(x)
        x = add_time_cond(x, time_mlp(t_in, c2, f"t_up_{d}"))
        for i in range(blocks_per_stage):
            x = RestormerBlock(c2, num_heads=num_heads, window_size=window_size,
                               ffn_expand=ffn_expand, name=f"dec_{d}_{i}")(x)

    out = tf.keras.layers.Conv2D(1, 1, padding='same', activation=None, name="out")(x)
    return tf.keras.Model(inputs=[inp, t_in], outputs=out, name="DiffusionRestormer_MAR_Opt")

# =========================
# 7) 训练封装（数值稳定 + 正确 LossScale）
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
                 pred_type: str = DiffusionConfig.PRED_TYPE):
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

    def call(self, inputs, training=False):
        # 仅占位
        if isinstance(inputs, (list, tuple)):
            x = inputs[0]
        else:
            x = inputs
        return tf.identity(x)

    @property
    def metrics(self):
        return [self.loss_tracker, self.var_mae, self.mae_in, self.mae_bg]

    @staticmethod
    def _maxpool01(x, k):
        if isinstance(k, int): k = [1,k,k,1]
        return tf.nn.max_pool2d(x, ksize=k, strides=1, padding='SAME')

    @classmethod
    def _dilate01(cls, m01, k): return cls._maxpool01(m01, k)
    @classmethod
    def _erode01(cls, m01, k):  return 1.0 - cls._maxpool01(1.0 - m01, k)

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
        return tf.clip_by_value(1.0 - near, 0.0, 1.0)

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
        a_bar_t = self.schedule.gather(self.schedule.alpha_bars, t)[:, None, None, None]
        sqrt_ab = tf.sqrt(a_bar_t); sqrt_1m = tf.sqrt(1.0 - a_bar_t)
        return sqrt_ab * y_true + sqrt_1m * eps

    def _loss_core(self, x, y, m):
        B = tf.shape(x)[0]
        m01 = _ensure_mask01(m)
        t = tf.random.uniform([B], 0, self.schedule.timesteps, dtype=tf.int32)
        eps = tf.random.normal(tf.shape(y), dtype=tf.float32)
        x_t = self._add_noise(y, t, eps)
        w_var_map, far_bg = self._build_weight_maps(m01)

        t_emb = sinusoidal_embedding(t, self.base.input[1].shape[-1])
        xt_and_x = tf.concat([x_t, x], axis=-1)
        pred_var = self.base([xt_and_x, t_emb], training=True)
        pred_dtype = pred_var.dtype

        if self.pred_type == "v":
            a_bar_t = self.schedule.gather(self.schedule.alpha_bars, t)[:, None, None, None]
            sqrt_ab = tf.sqrt(a_bar_t)
            sqrt_1m = tf.sqrt(1.0 - a_bar_t)
            target_v = sqrt_ab * eps - sqrt_1m * y
            target_v  = tf.cast(target_v,  pred_dtype)
            w_var_map = tf.cast(w_var_map, pred_dtype)
            var_loss_map = tf.abs(pred_var - target_v) * w_var_map
        else:
            w_var_map = tf.cast(w_var_map, pred_dtype)
            var_loss_map = tf.abs(pred_var - tf.cast(eps, pred_dtype)) * w_var_map

        var_loss = tf.reduce_mean(tf.cast(var_loss_map, tf.float32))

        # 背景一致性（float32 计算）
        a_bar_t = self.schedule.gather(self.schedule.alpha_bars, t)[:, None, None, None]
        sqrt_ab = tf.sqrt(a_bar_t)
        sqrt_1m = tf.sqrt(1.0 - a_bar_t)
        if self.pred_type == "v":
            pred_var_f32 = tf.cast(pred_var, tf.float32)
            x0_hat = sqrt_ab * x_t - sqrt_1m * pred_var_f32
        else:
            pred_var_f32 = tf.cast(pred_var, tf.float32)
            x0_hat = (x_t - sqrt_1m * pred_var_f32) / (sqrt_ab + 1e-6)

        far_bg = tf.cast(far_bg, tf.float32)
        bg_res = tf.abs(x0_hat - x) * far_bg
        bg_loss = tf.reduce_mean(bg_res)

        total_loss = var_loss + self.lambda_bg_res * bg_loss
        return total_loss, var_loss, pred_var, eps, m01

    def train_step(self, data):
        x, y, m = data
        # Sanitize again at train_step level (双保险)
        x, y, m = MARDataLoader._sanitize(x, y, m)

        with tf.GradientTape() as tape:
            total_loss, var_loss, pred_var, eps, m01 = self._loss_core(x, y, m)
            # 正确处理混合精度的 LossScale
            if isinstance(self.optimizer, tf.keras.mixed_precision.LossScaleOptimizer):
                scaled_loss = self.optimizer.get_scaled_loss(total_loss)

        if isinstance(self.optimizer, tf.keras.mixed_precision.LossScaleOptimizer):
            scaled_grads = tape.gradient(scaled_loss, self.trainable_variables)
            grads = self.optimizer.get_unscaled_gradients(scaled_grads)
        else:
            grads = tape.gradient(total_loss, self.trainable_variables)

        # 梯度裁剪 + 非有限梯度归零
        new_grads = []
        for g in grads:
            if g is None:
                new_grads.append(None)
                continue
            g = tf.where(tf.math.is_finite(g), g, tf.zeros_like(g))
            g = tf.clip_by_value(g, -1.0, 1.0)
            new_grads.append(g)
        self.optimizer.apply_gradients(zip(new_grads, self.trainable_variables))

        # 统计指标（float32 域）
        self.loss_tracker.update_state(tf.cast(total_loss, tf.float32))
        self.var_mae.update_state(tf.cast(var_loss, tf.float32))
        pred_for_mae = tf.cast(pred_var, tf.float32)
        eps_f32 = tf.cast(eps, tf.float32)
        self.mae_in.update_state(
            tf.reduce_sum(tf.abs(pred_for_mae - eps_f32) * m01) / (tf.reduce_sum(m01) + 1e-6)
        )
        self.mae_bg.update_state(
            tf.reduce_sum(tf.abs(pred_for_mae - eps_f32) * (1.0 - m01)) / (tf.reduce_sum(1.0 - m01) + 1e-6)
        )
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y, m = data
        x, y, m = MARDataLoader._sanitize(x, y, m)
        total_loss, var_loss, pred_var, eps, m01 = self._loss_core(x, y, m)
        self.loss_tracker.update_state(tf.cast(total_loss, tf.float32))
        self.var_mae.update_state(tf.cast(var_loss, tf.float32))
        pred_for_mae = tf.cast(pred_var, tf.float32)
        eps_f32 = tf.cast(eps, tf.float32)
        self.mae_in.update_state(
            tf.reduce_sum(tf.abs(pred_for_mae - eps_f32) * m01) / (tf.reduce_sum(m01) + 1e-6)
        )
        self.mae_bg.update_state(
            tf.reduce_sum(tf.abs(pred_for_mae - eps_f32) * (1.0 - m01)) / (tf.reduce_sum(1.0 - m01) + 1e-6)
        )
        return {m.name: m.result() for m in self.metrics}

# =========================
# 8) 训练/推理/预览
# =========================

def train_diffusion_mar(epochs=50, batch_size=1, lr=1e-4,
                        timesteps=1000, beta_start=1e-4, beta_end=2e-2,
                        export_weights="results/diff_restormer_opt.weights.h5"):

    if DiffusionConfig.USE_MIXED_PRECISION:
        print("[INFO] 启用混合精度训练 (mixed_float16)")
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
    else:
        print("[INFO] 已禁用混合精度 -> 全 float32 训练")

    # XLA（可按需关闭调试）
    tf.config.optimizer.set_jit(True)

    # 分布式
    strategy = tf.distribute.MirroredStrategy()
    num_devices = strategy.num_replicas_in_sync
    print(f"[INFO] 检测到 {num_devices} 个设备")

    global_batch = batch_size
    if num_devices > 0 and global_batch % num_devices != 0:
        adj = max(num_devices, (global_batch // num_devices) * num_devices)
        print(f"[WARNING] batch_size={global_batch} 不能被设备数 {num_devices} 整除 -> 调整为 {adj}")
        global_batch = adj
    per_replica_batch = max(1, global_batch // max(1, num_devices))
    print(f"[INFO] 全局 batch_size={global_batch}, 每副本 batch_size={per_replica_batch}")

    with strategy.scope():
        schedule = (CosineDiffusionSchedule(timesteps)
                    if DiffusionConfig.SCHEDULE == "cosine"
                    else DiffusionSchedule(timesteps, beta_start, beta_end))

        base = build_diffusion_restormer(
            Config.IMAGE_SIZE, DiffusionConfig.TIME_EMB_DIM,
            base_width=DiffusionConfig.BASE_WIDTH,
            depth=DiffusionConfig.RESTORMER_DEPTH,
            blocks_per_stage=DiffusionConfig.RESTORMER_BLOCKS,
            num_heads=DiffusionConfig.NUM_HEADS,
            window_size=DiffusionConfig.WINDOW_SIZE,
            ffn_expand=DiffusionConfig.FFN_EXPAND,
        )
        print("[INFO] Restormer-U 优化模型架构:")
        base.summary()

        wrapper = DiffusionMARTrainer(base, schedule, pred_type=DiffusionConfig.PRED_TYPE)

        # 优化器（默认较小 LR，避免初期发散）
        if DiffusionConfig.USE_MIXED_PRECISION:
            opt_base = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
            opt = tf.keras.mixed_precision.LossScaleOptimizer(opt_base)
        else:
            opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)

        wrapper.compile(optimizer=opt, run_eagerly=False)

        # 先跑一次 dummy build
        dummy_xtx = tf.zeros((per_replica_batch, Config.IMAGE_HEIGHT, Config.IMAGE_WIDTH, 2), tf.float32)
        dummy_t   = tf.zeros((per_replica_batch, DiffusionConfig.TIME_EMB_DIM), tf.float32)
        _ = base([dummy_xtx, dummy_t], training=False)

    # 数据集
    loader = MARDataLoader(use_mask=True)
    loader.manager.print_stats()

    train_ds = loader.create_dataset(
        "train",
        batch_size=global_batch,
        shuffle=True,
        repeat=True,
        augment=True,
        drop_remainder=True,
    )

    val_ds = loader.create_dataset(
        "val",
        batch_size=global_batch,
        shuffle=False,
        repeat=False,
        augment=False,
        drop_remainder=True,
    )

    train_steps = loader.steps_per_epoch("train", global_batch, drop_remainder=True)
    val_steps   = loader.steps_per_epoch("val",   global_batch, drop_remainder=True)

    n_train = len(loader.manager.get("train"))
    n_val   = len(loader.manager.get("val"))
    print(f"[INFO] n_train={n_train}, n_val={n_val}, steps: train={train_steps}, val={val_steps}")

    if val_steps == 0:
        print("[WARNING] 验证集样本不足以在所有 GPU 上做一次完整 step，将跳过验证")
        val_ds = None
        val_steps = None

    os.makedirs(os.path.dirname(export_weights) or ".", exist_ok=True)
    ckpt_dir = os.path.dirname(export_weights)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            export_weights,
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
            monitor="val_loss" if val_steps else "loss",
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss" if val_steps else "loss",
            factor=0.5,
            patience=5,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(ckpt_dir, "training_log_restormer_opt.csv")),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss" if val_steps else "loss",
            patience=15,
            verbose=1,
            restore_best_weights=True,
        ),
    ]

    print("[INFO] 开始训练 Restormer-U 扩散模型 (显存优化 + NaN 防护版)...")
    wrapper.fit(
        train_ds,
        steps_per_epoch=train_steps,
        epochs=epochs,
        validation_data=val_ds,
        validation_steps=val_steps,
        callbacks=callbacks,
        verbose=1,
    )
    print(f"[OK] 训练完成, 权重保存到: {export_weights}")

# 推理与预览部分保持与原版一致，仅在必要处确保 dtype 安全

def ddim_steps_indices(T: int, N: int) -> List[int]:
    if N >= T: return list(range(T, -1, -1))
    skip = max(1, T // N)
    idxs = list(range(T, -1, -skip))
    if idxs[-1] != 0: idxs.append(0)
    return idxs


def diffusion_infer_folder(weights_path: str, baseline_files: List[str],
                           timesteps=1000, beta_start=1e-4, beta_end=2e-2,
                           sample_steps=20, save_dir="results/infer_diff_opt"):
    os.makedirs(save_dir, exist_ok=True)

    if DiffusionConfig.USE_MIXED_PRECISION:
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)

    schedule = CosineDiffusionSchedule(timesteps) if DiffusionConfig.SCHEDULE=="cosine" \
               else DiffusionSchedule(timesteps, beta_start, beta_end)
    model = build_diffusion_restormer(Config.IMAGE_SIZE, DiffusionConfig.TIME_EMB_DIM,
                                      base_width=DiffusionConfig.BASE_WIDTH,
                                      depth=DiffusionConfig.RESTORMER_DEPTH,
                                      blocks_per_stage=DiffusionConfig.RESTORMER_BLOCKS,
                                      num_heads=DiffusionConfig.NUM_HEADS,
                                      window_size=DiffusionConfig.WINDOW_SIZE,
                                      ffn_expand=DiffusionConfig.FFN_EXPAND)
    model.load_weights(weights_path)
    T = schedule.timesteps
    idxs = ddim_steps_indices(T, sample_steps)

    for fp in baseline_files:
        print(f"[INFO] 推理: {fp}")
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
    print(f"[OK] 扩散推理完成, 结果保存到: {save_dir}")


def save_preview_grid(weights_path: str, infer_glob: str,
                      timesteps=1000, beta_start=1e-4, beta_end=2e-2,
                      sample_steps=20, max_rows=4,
                      save_path="results/preview_diffusion_restormer_opt.png"):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    files = sorted(glob.glob(infer_glob))[:max_rows]
    if not files:
        raise ValueError(f"未匹配到文件: {infer_glob}")

    if DiffusionConfig.USE_MIXED_PRECISION:
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)

    schedule = CosineDiffusionSchedule(timesteps) if DiffusionConfig.SCHEDULE=="cosine" \
               else DiffusionSchedule(timesteps, beta_start, beta_end)
    model = build_diffusion_restormer(Config.IMAGE_SIZE, DiffusionConfig.TIME_EMB_DIM,
                                      base_width=DiffusionConfig.BASE_WIDTH,
                                      depth=DiffusionConfig.RESTORMER_DEPTH,
                                      blocks_per_stage=DiffusionConfig.RESTORMER_BLOCKS,
                                      num_heads=DiffusionConfig.NUM_HEADS,
                                      window_size=DiffusionConfig.WINDOW_SIZE,
                                      ffn_expand=DiffusionConfig.FFN_EXPAND)
    model.load_weights(weights_path)
    T = schedule.timesteps
    idxs = ddim_steps_indices(T, sample_steps)
    rows = len(files)
    fig, axes = plt.subplots(rows, 3, figsize=(12, 4*rows))
    if rows == 1: axes = np.expand_dims(axes, 0)

    def norm01(a):
        a = a.astype(np.float32)
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)
        return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)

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
        axes[r,0].imshow(norm01(xb), cmap="gray");  axes[r,0].set_title("Baseline"); axes[r,0].axis("off")
        axes[r,1].imshow(norm01(x0), cmap="gray");  axes[r,1].set_title("Restormer Output"); axes[r,1].axis("off")
        axes[r,2].imshow(norm01(diff), cmap="hot"); axes[r,2].set_title("Abs Diff"); axes[r,2].axis("off")
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[OK] 预览图保存到: {save_path}")

# =========================
# 9) CLI
# =========================

def main():
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    parser = argparse.ArgumentParser(description="MAR 条件扩散 - 显存优化 + NaN 防护版 - Restormer-U")
    parser.add_argument("--mode", type=str, default="inspect",
                        choices=["inspect", "visualize", "train_diff", "infer_diff", "preview_diff"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=1, help="全局批次大小")
    parser.add_argument("--lr", type=float, default=3e-5)  # 更稳的默认学习率
    parser.add_argument("--infer_glob", type=str, default="")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=2e-2)
    parser.add_argument("--sample_steps", type=int, default=25)
    parser.add_argument("--max_rows", type=int, default=4)
    parser.add_argument("--weights", type=str, default="results/diff_restormer_opt.weights.h5")

    parser.add_argument("--base_width", type=int, default=32, help="基础通道数")
    parser.add_argument("--depth", type=int, default=3, help="网络深度")
    parser.add_argument("--blocks", type=int, default=1, help="每stage的block数")
    parser.add_argument("--heads", type=int, default=4, help="注意力头数")
    parser.add_argument("--window", type=int, default=8, help="窗口大小")
    parser.add_argument("--no_mixed_precision", action="store_true", help="禁用混合精度")
    parser.add_argument("--image_size", type=int, default=512, help="图像尺寸")

    args = parser.parse_args()

    DiffusionConfig.BASE_WIDTH = args.base_width
    DiffusionConfig.RESTORMER_DEPTH = args.depth
    DiffusionConfig.RESTORMER_BLOCKS = args.blocks
    DiffusionConfig.NUM_HEADS = args.heads
    DiffusionConfig.WINDOW_SIZE = args.window
    DiffusionConfig.USE_MIXED_PRECISION = not args.no_mixed_precision

    if args.image_size != 512:
        Config.IMAGE_HEIGHT = args.image_size
        Config.IMAGE_WIDTH = args.image_size
        Config.IMAGE_SIZE = (args.image_size, args.image_size, 1)

    print("\n" + "="*72)
    print("  MAR - 条件扩散 - 显存优化 + NaN 防护版 - Restormer-U ")
    print("="*72)
    Config.print_config()
    print(f"显存优化配置:")
    print(f"  混合精度: {DiffusionConfig.USE_MIXED_PRECISION}")
    print(f"  BASE_WIDTH: {DiffusionConfig.BASE_WIDTH}")
    print(f"  DEPTH: {DiffusionConfig.RESTORMER_DEPTH}")
    print(f"  WINDOW_SIZE: {DiffusionConfig.WINDOW_SIZE}")
    print(f"  图像尺寸: {Config.IMAGE_HEIGHT}x{Config.IMAGE_WIDTH}")
    print("="*72)

    if args.mode == "inspect":
        loader = MARDataLoader(use_mask=False)
        loader.manager.print_stats()
        ds = loader.create_dataset("train", batch_size=1, shuffle=False, repeat=False, drop_remainder=False)
        for i, (xb, yb) in enumerate(ds.take(2)):
            print(f"Batch {i}: x {xb.shape} y {yb.shape}")
            print(f"  x[min,max,mean]={tf.reduce_min(xb).numpy():.4f}, {tf.reduce_max(xb).numpy():.4f}, {tf.reduce_mean(xb).numpy():.4f}")
            print(f"  y[min,max,mean]={tf.reduce_min(yb).numpy():.4f}, {tf.reduce_max(yb).numpy():.4f}, {tf.reduce_mean(yb).numpy():.4f}")
    elif args.mode == "visualize":
        loader = MARDataLoader(use_mask=True)
        ds = loader.create_dataset("train", batch_size=1, shuffle=True, repeat=False, augment=True, drop_remainder=False)
        visualize_samples(ds, use_mask=True, num=2, save_path=os.path.join(Config.RESULTS_PATH, "samples_opt.png"))
    elif args.mode == "train_diff":
        train_diffusion_mar(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                            timesteps=args.timesteps, beta_start=args.beta_start, beta_end=args.beta_end,
                            export_weights=args.weights)
    elif args.mode == "infer_diff":
        if not args.infer_glob:
            raise SystemExit("--infer_glob 必须提供")
        files = sorted(glob.glob(args.infer_glob))
        if not files:
            raise SystemExit(f"未匹配到文件: {args.infer_glob}")
        diffusion_infer_folder(args.weights, files, args.timesteps, args.beta_start, args.beta_end,
                               args.sample_steps, save_dir=os.path.join(Config.RESULTS_PATH, "infer_diff_opt"))
    elif args.mode == "preview_diff":
        if not args.infer_glob:
            raise SystemExit("--infer_glob 必须提供")
        save_preview_grid(args.weights, args.infer_glob, args.timesteps, args.beta_start, args.beta_end,
                          args.sample_steps, args.max_rows,
                          save_path=os.path.join(Config.RESULTS_PATH, "preview_diffusion_restormer_opt.png"))
    else:
        raise SystemExit("未知模式")

if __name__ == "__main__":
    main()
