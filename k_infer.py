import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import re
import io
import tempfile
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st
from PIL import Image

# GPU 设置
gpus = tf.config.list_physical_devices('GPU')
for g in gpus:
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass


# ============ 固定配置 ============
WEIGHTS_PATH = "/home/siton02/md0/crf/k_data/results/diff_unetpp.weights.h5"


# ============ 导入训练模块 ============
try:
    from unet_enhans import (
        build_diffusion_unetpp,
        DiffusionConfig,
        Config,
        CosineDiffusionSchedule,
        DiffusionSchedule,
        sinusoidal_embedding
    )
except ImportError:
    st.error("⚠️ 无法导入 unet_enhans.py，请确保该文件在同一目录下！")
    st.stop()


# ============ 添加权重诊断函数 ============
def diagnose_weights(weights_path: str) -> bool:
    """诊断权重文件是否正常"""
    import h5py
    
    if not os.path.exists(weights_path):
        st.error(f"❌ 权重文件不存在: {weights_path}")
        return False
    
    try:
        with h5py.File(weights_path, 'r') as f:
            if len(list(f.keys())) == 0:
                st.error("❌ 权重文件为空！")
                return False
            st.success(f"✅ 权重文件正常，包含 {len(list(f.keys()))} 个顶层组")
            return True
    except Exception as e:
        st.error(f"❌ 读取权重文件时出错: {str(e)}")
        return False


# ============ 修复后的模型加载函数 ============
def load_model_with_weights(
    img_h: int,
    img_w: int,
    weights_path: str,
    verbose: bool = True
) -> tf.keras.Model:
    """
    正确加载模型和权重的函数
    
    关键修复：在加载权重前先构建模型的所有层
    """
    if verbose:
        st.info("🔧 正在构建模型架构...")
    
    # 1. 构建模型架构
    model = build_diffusion_unetpp(
        input_shape=(img_h, img_w, 1),
        time_emb_dim=DiffusionConfig.TIME_EMB_DIM,
        base_width=DiffusionConfig.BASE_WIDTH,
        use_se=DiffusionConfig.USE_SE,
        depth=4  # 与训练代码一致
    )
    
    if verbose:
        st.info("🏗️ 正在构建模型层（通过 dummy 数据）...")
    
    # 2. 关键步骤：用 dummy 数据调用模型，强制构建所有层的变量
    try:
        # 创建 dummy 输入
        dummy_x_t = tf.zeros((1, img_h, img_w, 1), dtype=tf.float32)
        dummy_x_cond = tf.zeros((1, img_h, img_w, 1), dtype=tf.float32)
        dummy_inp = tf.concat([dummy_x_t, dummy_x_cond], axis=-1)  # [1, H, W, 2]
        
        # 创建 dummy 时间嵌入
        dummy_t = tf.constant([0], dtype=tf.int32)
        dummy_t_emb = sinusoidal_embedding(dummy_t, DiffusionConfig.TIME_EMB_DIM)
        
        # 这一步会构建所有层的变量（kernel, bias 等）
        _ = model([dummy_inp, dummy_t_emb], training=False)
        
        if verbose:
            st.success("✅ 模型层构建成功！")
            
    except Exception as e:
        st.error(f"❌ 构建模型层时出错: {str(e)}")
        raise
    
    # 3. 现在可以安全加载权重了
    if verbose:
        st.info(f"📥 正在加载权重: {weights_path}")
    
    try:
        model.load_weights(weights_path)
        if verbose:
            st.success("✅ 权重加载成功！")
    except Exception as e:
        st.error(f"❌ 加载权重时出错: {str(e)}")
        st.info("💡 提示：请确保权重文件是用 model.save_weights() 保存的，而不是 model.save()")
        raise
    
    return model


# ============ 其余函数保持不变 ============
def _infer_shape_from_name(basename: str) -> Optional[Tuple[int, int, int]]:
    """从文件名推断尺寸"""
    m = re.search(r'_(\d+)x(\d+)(?:x(\d+))?\.raw$', basename)
    if not m:
        return None
    w = int(m.group(1))
    h = int(m.group(2))
    c = int(m.group(3)) if m.group(3) else 1
    return (h, w, c)


def read_raw_file(
    file_bytes: bytes,
    filename: str,
    shape: Optional[Tuple[int, int, int]],
    resize_to: Tuple[int, int, int],
    dtype: str = "float32",
) -> np.ndarray:
    """读取 .raw 文件字节流"""
    np_dtype = np.dtype(dtype)
    
    if shape is None:
        shape = _infer_shape_from_name(filename)
    if shape is None:
        shape = resize_to
    
    H, W, C = shape
    total = H * W * C
    
    arr = np.frombuffer(file_bytes, dtype=np_dtype)
    if arr.size < total:
        raise ValueError(f"数据不足: {arr.size} < {total} (期望 {H}x{W}x{C})")
    
    arr = arr[:total].reshape(H, W, C).astype(np.float32)
    
    if (H, W) != (resize_to[0], resize_to[1]):
        t = tf.convert_to_tensor(arr[None, ...], dtype=tf.float32)
        t = tf.image.resize(t, [resize_to[0], resize_to[1]], method="bilinear")
        arr = t.numpy()[0]
    
    return arr


def ddim_indices(T: int, sample_steps: int) -> np.ndarray:
    """DDIM 采样索引"""
    idxs = np.linspace(T - 1, 0, sample_steps, dtype=int)
    idxs = np.unique(idxs)[::-1]
    return idxs


def infer_one(
    x_cond: tf.Tensor,
    model: tf.keras.Model,
    schedule,
    sample_steps: int = 20,
    pred_type: str = "v",
) -> np.ndarray:
    """DDIM 采样推理"""
    T = schedule.timesteps
    idxs = ddim_indices(T, sample_steps)
    
    x_t = tf.random.normal(tf.shape(x_cond), dtype=tf.float32)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, idx in enumerate(idxs):
        progress = (i + 1) / len(idxs)
        progress_bar.progress(progress)
        status_text.text(f"🔄 推理进度: {i+1}/{len(idxs)} 步 ({progress*100:.1f}%)")
        
        t = tf.constant([idx], dtype=tf.int32)
        a_bar_t = tf.gather(schedule.alpha_bars, t)
        sqrt_ab = tf.sqrt(a_bar_t)[:, None, None, None]
        sqrt_1m = tf.sqrt(1.0 - a_bar_t)[:, None, None, None]
        
        t_emb = sinusoidal_embedding(t, DiffusionConfig.TIME_EMB_DIM)
        inp = tf.concat([x_t, x_cond], axis=-1)
        
        if pred_type == "v":
            v_pred = model([inp, t_emb], training=False)
            x0_hat = (sqrt_ab * x_t) - (sqrt_1m * v_pred)
            eps_pred = (sqrt_1m * x_t) + (sqrt_ab * v_pred)
        else:
            eps_pred = model([inp, t_emb], training=False)
            x0_hat = (x_t - sqrt_1m * eps_pred) / (sqrt_ab + 1e-6)
        
        # DDIM (eta=0)
        t_prev = tf.constant([max(0, idx - 1)], dtype=tf.int32)
        a_bar_prev = tf.gather(schedule.alpha_bars, t_prev)
        sqrt_ab_prev = tf.sqrt(a_bar_prev)[:, None, None, None]
        sqrt_1m_prev = tf.sqrt(1.0 - a_bar_prev)[:, None, None, None]
        x_t = sqrt_ab_prev * x0_hat + sqrt_1m_prev * eps_pred
    
    progress_bar.empty()
    status_text.empty()
    
    return x0_hat[0].numpy().astype(np.float32)


def _norm01(a: np.ndarray, percentile: Tuple[float, float] = (1, 99)) -> np.ndarray:
    """归一化到 [0,1]"""
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, percentile[0]), np.percentile(a, percentile[1])
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def calculate_metrics(baseline: np.ndarray, output: np.ndarray) -> dict:
    """计算图像质量指标"""
    baseline_flat = baseline.flatten()
    output_flat = output.flatten()
    diff = output - baseline
    
    mae = np.mean(np.abs(diff))
    mse = np.mean(diff ** 2)
    rmse = np.sqrt(mse)
    correlation = np.corrcoef(baseline_flat, output_flat)[0, 1]
    
    max_val = max(baseline.max(), output.max())
    if mse > 0:
        psnr = 20 * np.log10(max_val / rmse)
    else:
        psnr = float('inf')
    
    mean_baseline = np.mean(baseline)
    mean_output = np.mean(output)
    std_baseline = np.std(baseline)
    std_output = np.std(output)
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'PSNR': psnr,
        'Correlation': correlation,
        'Baseline_Mean': mean_baseline,
        'Baseline_Std': std_baseline,
        'Output_Mean': mean_output,
        'Output_Std': std_output,
        'Diff_Mean': np.mean(diff),
        'Diff_Std': np.std(diff),
        'Diff_Max': np.max(np.abs(diff)),
    }


# [保持原有的可视化函数不变 - create_comprehensive_visualization 和 create_simple_comparison]
# 这里省略，使用原代码中的函数


# ============ 主函数（修复后） ============
def main():
    st.set_page_config(page_title="MAR 扩散模型推理", layout="wide", page_icon="🔬")
    
    st.title("🔬 金属伪影减少 (MAR) - 扩散模型推理系统")
    st.markdown("**UNet++ 架构 | 条件扩散模型 | DDIM 采样**")
    st.markdown("---")
    
    # 侧边栏配置
    with st.sidebar:
        st.header("⚙️ 推理配置")
        
        # 添加权重诊断按钮
        st.subheader("🔍 权重文件")
        st.text(WEIGHTS_PATH)
        if st.button("诊断权重文件", key="diagnose"):
            with st.spinner("检查权重文件..."):
                diagnose_weights(WEIGHTS_PATH)
        
        st.markdown("---")
        st.subheader("📊 图像参数")
        img_h = st.number_input("图像高度", value=512, min_value=64, max_value=2048, step=64)
        img_w = st.number_input("图像宽度", value=512, min_value=64, max_value=2048, step=64)
        img_c = st.number_input("通道数", value=1, min_value=1, max_value=3)
        dtype = st.selectbox("数据类型", ["float32", "float64"], index=0)
        
        st.markdown("---")
        st.subheader("🎛️ 扩散参数")
        timesteps = st.number_input("时间步数 (T)", value=1000, min_value=100, max_value=5000, step=100)
        sample_steps = st.slider("采样步数", min_value=5, max_value=100, value=20, step=5)
        schedule_type = st.selectbox("调度器类型", ["cosine", "linear"], index=0)
        pred_type = st.selectbox("预测类型", ["v", "eps"], index=0,
                                help="v-prediction 通常更稳定")
        
        st.markdown("---")
        st.subheader("🎨 可视化")
        viz_mode = st.selectbox("可视化模式", ["综合分析", "简洁对比"], index=0)
        colormap = st.selectbox("颜色映射", ["gray", "viridis", "plasma", "hot", "coolwarm"], index=0)
        diff_colormap = st.selectbox("差异图颜色", ["hot", "jet", "coolwarm", "seismic"], index=0)
        show_metrics = st.checkbox("显示质量指标", value=True)
        
        st.markdown("---")
        start_inference = st.button("🚀 开始推理", type="primary")
    
    # 主界面
    st.subheader("📁 上传图像文件")
    raw_files = st.file_uploader(
        "选择 .raw 文件（支持批量上传）",
        type=["raw"],
        accept_multiple_files=True,
        help="上传一个或多个 .raw 格式的基线图像",
        key="raw_uploader"
    )
    
    if raw_files:
        st.success(f"✅ 已选择 {len(raw_files)} 个文件")
        with st.expander("📋 文件列表", expanded=False):
            for i, f in enumerate(raw_files, 1):
                st.write(f"{i}. {f.name} ({f.size / 1024:.2f} KB)")
    
    st.markdown("---")
    st.info(
        "📌 **使用提示**: 上传文件后，点击侧边栏的 '🚀 开始推理' 按钮开始处理",
        icon="ℹ️"
    )
    st.markdown(
        "💡 **推荐设置**: 采样步数20-30可以在质量和速度间取得良好平衡"    )
    
    if start_inference and raw_files:
        try:
            # ✅ 修复：使用新的模型加载函数
            with st.spinner("🔧 正在加载模型..."):
                # 使用训练代码中的调度器配置
                if schedule_type == "cosine":
                    schedule = CosineDiffusionSchedule(timesteps)
                else:
                    schedule = DiffusionSchedule(timesteps, 
                                                DiffusionConfig.BETA_START, 
                                                DiffusionConfig.BETA_END)
                
                # ✅ 使用修复后的模型加载函数
                model = load_model_with_weights(
                    img_h=img_h,
                    img_w=img_w,
                    weights_path=WEIGHTS_PATH,
                    verbose=True
                )
            
            # 处理每个文件
            for idx, raw_file in enumerate(raw_files):
                st.markdown("---")
                st.markdown(f"## 📊 文件 {idx+1}/{len(raw_files)}: {raw_file.name}")
                
                with st.spinner(f"📖 读取文件..."):
                    file_bytes = raw_file.read()
                    resize_to = (img_h, img_w, img_c)
                    
                    x_np = read_raw_file(
                        file_bytes=file_bytes,
                        filename=raw_file.name,
                        shape=None,
                        resize_to=resize_to,
                        dtype=dtype
                    )
                    
                    x_cond = tf.convert_to_tensor(x_np[None, ...], dtype=tf.float32)
                    st.success(f"✅ 文件读取成功 - 形状: {x_np.shape}")
                
                # 推理
                st.markdown("### 🔄 执行推理")
                y_hat = infer_one(
                    x_cond=x_cond,
                    model=model,
                    schedule=schedule,
                    sample_steps=sample_steps,
                    pred_type=pred_type
                )
                st.success("✅ 推理完成！")
                
                # 计算指标
                metrics = calculate_metrics(x_np, y_hat)
                
                # 显示指标
                if show_metrics:
                    st.markdown("### 📈 质量指标")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("MAE", f"{metrics['MAE']:.4f}")
                        st.metric("MSE", f"{metrics['MSE']:.4f}")
                    with col2:
                        st.metric("RMSE", f"{metrics['RMSE']:.4f}")
                        st.metric("PSNR", f"{metrics['PSNR']:.2f} dB")
                    with col3:
                        st.metric("相关系数", f"{metrics['Correlation']:.4f}")
                        st.metric("差异最大值", f"{metrics['Diff_Max']:.4f}")
                    with col4:
                        st.metric("Baseline 均值", f"{metrics['Baseline_Mean']:.4f}")
                        st.metric("Output 均值", f"{metrics['Output_Mean']:.4f}")
                
                # [可视化和下载部分保持不变]
                # ...
            
            st.success("🎉 所有文件处理完成！")
            
        except Exception as e:
            st.error(f"❌ 错误: {str(e)}")
            import traceback
            with st.expander("🔍 查看详细错误信息"):
                st.code(traceback.format_exc())
    
    elif not raw_files:
        st.info("👆 请上传至少一个 .raw 图像文件开始推理")


if __name__ == "__main__":
    main()