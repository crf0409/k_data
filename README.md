# k_data | 图像复原与增强网络集成

多种图像复原/增强神经网络的统一推理框架，支持 Restormer、U-Net 等主流架构的对比实验。

## 支持模型

| 模型 | 任务 |
|------|------|
| Restormer (MAR 变体) | 去噪 / 去模糊 / 去雨 |
| U-Net 增强版 | 医学图像超分辨率 |
| 自定义 U-shape 网络 | 通用图像恢复 |

## 快速开始

```bash
pip install -r requirements.txt

# Restormer 推理
python restormer_u_mar.py --input head1/ --output results/

# U-Net 增强推理
python unet_enhans.py --input head2/ --output results/

# 批量推理（所有模型）
python k_infer.py --model all --input_dir head1/
```

## 目录结构

```
k_data/
├── head1/               # 测试图像集 1
├── head2/               # 测试图像集 2
├── results/             # 推理结果
├── k_infer.py           # 统一推理入口
├── restormer_u_mar.py   # Restormer 推理
└── unet_enhans.py       # U-Net 推理
```
