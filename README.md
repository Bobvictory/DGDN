# DGDN - 深度引导去雾网络

> 一个基于 PyTorch 的联合去雾超分辨率网络，融合深度引导注意力机制与目标检测反馈，专为有雾监控场景下的车辆检测任务设计。

## 项目概述

DGDN（Depth-Guided Dehazing Network，深度引导去雾网络）是一个深度学习框架，能够同时完成**图像去雾**、**超分辨率重建（SR）**和**车辆检测**三大任务。该项目将深度引导注意力机制（DepthGuidedCBAM）与 U-Net 风格的编码器-解码器架构相结合，并利用 YOLOv8 进行在线车辆检测反馈，在训练过程中自适应调整超分辨率损失权重。

**核心创新点**：DGDN 采用端到端联合优化方式同时处理去雾和超分辨率，而非传统流程中将两者分开处理。模型还额外包含一个深度预测分支，以及一个闭环检测反馈机制，能够帮助模型聚焦于语义上重要的区域（如车辆）。

## 核心特性

- **联合去雾 + 超分辨率**：单个端到端模型同时完成去雾和超分辨率任务
- **深度引导 CBAM 注意力**：创新性地将预测深度信息融入通道注意力和空间注意力
- **自适应权重调度**：训练过程中利用 YOLOv8 车辆检测反馈，动态调整超分辨率损失权重
- **深度预测分支**：辅助分支在去雾输出的同时预测场景深度图
- **多任务联合损失**：结合 Charbonnier 损失、拉普拉斯损失和 VGG 感知损失
- **VisDrone 数据集支持**：包含雾气生成工具和航拍车辆检测数据集的微调流程

## 网络架构

```
输入 (haze_img, depth_img)
         │
         ▼
┌─────────────────────────────────────────┐
│           编码器 (4 个阶段)              │
│  Conv → BatchNorm → ReLU → Pool → CBAM │
│     (每个阶段使用深度引导注意力)           │
└─────────────────┬───────────────────────┘
                  ▼
┌─────────────────────────────────────────┐
│              瓶颈层 (Bottleneck)         │
│              Conv2d → ReLU              │
└─────────────────┬───────────────────────┘
                  ▼
┌─────────────────────────────────────────┐
│           解码器 (4 个阶段)              │
│  UpConv → Concat(skip) → Conv → CBAM   │
└─────────────────┬───────────────────────┘
                  ▼
          ┌───────┴───────┐
          ▼               ▼
    ┌──────────┐    ┌──────────────┐
    │  去雾输出 │    │  深度预测分支  │
    │          │    │   (Sigmoid)   │
    └────┬─────┘    └──────┬───────┘
         │                 │
         ▼                 ▼
┌─────────────────────────────────────────┐
│        深度感知选择性超分辨率模块          │
│  SimpleSRNet → 掩码引导特征融合          │
└─────────────────┬───────────────────────┘
                  ▼
        ┌─────────┴─────────┐
        ▼                   ▼
  ┌───────────┐    ┌──────────────┐
  │ 超分图像   │    │   超分掩码    │
  └───────────┘    └──────────────┘
```

### 核心模块说明

| 模块 | 文件 | 说明 |
|---|---|---|
| `EncoderBlock` | `nets.py` | 卷积 + 批归一化 + ReLU + 最大池化 + 深度引导 CBAM |
| `DecoderBlock` | `nets.py` | 转置卷积 + 拼接跳跃连接 + 卷积 + 深度引导 CBAM |
| `DehazeNet` | `nets.py` | 4 阶段带跳跃连接的编码器-解码器网络 |
| `DepthGuidedCBAM` | `modules.py` | 融合深度信息的 CBAM 通道与空间注意力模块 |
| `DepthAwareSelectiveSR` | `nets.py` | 基于深度选择性混合的超分辨率网络 |
| `JointDehazeWithSR` | `nets.py` | 整合去雾网络、超分辨率网络与 YOLO 反馈的完整模型 |
| `AdaptiveWeightScheduler` | `train.py` | 基于检测反馈的 SR 损失权重调度器 |

## 项目结构

```
DGDN-master/
├── nets.py                      # 所有模型定义（去雾网络、超分网络、联合网络）
├── modules.py                   # 深度引导 CBAM、深度可分离膨胀残差块、
│                                # 深度引导注意力块、残差密集块
├── train.py                     # 训练脚本，含自适应权重调度逻辑
├── loss.py                      # CharbonnierLoss、Laplacian_Loss、VGG_loss
├── dataset_loader.py            # SYNTHEIC 数据集加载器（原图/雾图/深度图三元组）
├── dataset_transform.py         # 图像变换（Resize、随机翻转、ToTensor）
├── utils.py                     # AvgLoss、VGG16 初始化工具
├── model/
│   └── vgg16.py                 # 用于感知损失的轻量级 VGG16
├── utils/
│   ├── haze_generator.py        # 基于大气散射模型的雾气生成器
│   ├── finetune_visdrone.py     # 冻结去雾模块后在 VisDrone 数据集上微调
│   ├── enhanced_model_evaluator.py   # 完整评估（SSIM、PSNR、检测指标等）
│   ├── test_detection_on_hazy_visdrone.py  # 以检测为中心的评估工具
│   ├── debug_detection_issue.py  # 分步骤检测问题调试工具
│   └── fix_training_detection.py # 检测置信度调优指南
├── yolov8_detect_car.py         # 独立 YOLO 车辆检测脚本
├── test_pil_format.py           # PIL 图像格式转换调试脚本
├── requirements.txt             # Python 依赖列表
├── README.md                    # 项目说明文档
├── Model_Testing.md             # 模型性能测试指南
└── VisDrone_Finetune.md         # VisDrone 数据集微调指南
```

## 环境安装

### 环境要求

- Python 3.8+
- CUDA 11.8+（推荐使用 GPU）
- NVIDIA GPU，显存至少 8GB

### 环境配置步骤

```bash
# 创建 conda 环境
conda create -n dgdn python=3.8 -y
conda activate dgdn

# 安装 PyTorch (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install numpy Pillow scipy tqdm matplotlib
pip install ultralytics opencv-python
```

### 依赖列表

```
torch>=1.10.0
torchvision>=0.11.0
numpy>=1.19.0
Pillow>=8.0.0
scipy>=1.5.0
tqdm>=4.50.0
matplotlib>=3.3.0
ultralytics>=8.0.0
opencv-python
```

## 数据集准备

### SYNTHEIC 数据集目录结构

项目使用配对数据集，目录结构如下：

```
SYNTHEIC/
├── original/           # 原始清晰图像
│   └── 0001/
│       ├── 0001_0001.jpg
│       └── ...
├── haze/              # 添加雾气的图像
│   └── 0001_0001_1.0_1.0.jpg
└── depth/             # 深度图 (.npy 格式)
    └── 0001/
        └── depth_npy/
            ├── 0001_0001_pred.npy
            └── ...
```

雾图文件名的格式为 `{场景ID}_{视角ID}_{大气光A}_{散射系数beta}`，例如 `0001_0001_1.0_1.0.jpg`。

### 为 VisDrone 数据集生成雾气

```bash
python utils/haze_generator.py \
    --visdrone_root /path/to/visdrone/dataset \
    --output_root /path/to/visdrone_haze \
    --split train
```

雾气生成器基于大气散射模型：
```
I(x) = J(x) * t(x) + A * (1 - t(x))
t(x) = exp(-beta * depth(x))
```

## 训练

### 主训练（SYNTHEIC 数据集）

```bash
python train.py \
    --root ./SYNTHEIC/ \
    --checkpoint ./checkpoint \
    --iter_num 50000 \
    --batch_size 4 \
    --lr 5e-4 \
    --img_size 1024 512 \
    --snapshot_epoch 10000
```

### 训练参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--root` | `./SYNTHEIC/` | 数据集根目录 |
| `--iter_num` | 100000 | 总训练迭代次数 |
| `--batch_size` | 4 | 训练批次大小 |
| `--lr` | 5e-4 | 初始学习率 |
| `--img_size` | `[1024, 512]` | 输入图像尺寸 `[宽, 高]` |
| `--sr_weight` | 1.0 | 超分辨率损失初始权重 |
| `--depth_weight` | 1.0 | 深度预测损失权重 |
| `--snapshot_epoch` | 10000 | 每 N 次迭代保存一次检查点 |

### 在 VisDrone 数据集上微调

冻结去雾模块，仅微调超分辨率和检测分支：

```bash
python utils/finetune_visdrone.py \
    --visdrone_root /path/to/visdrone_haze \
    --pretrained_path ./checkpoint/50000.pth \
    --checkpoint ./finetune_checkpoint \
    --batch_size 4 \
    --lr 1e-4 \
    --epochs 20
```

### 自适应权重调度机制

训练过程中，`AdaptiveWeightScheduler` 根据 YOLO 车辆检测反馈自动调整 SR 损失权重：

- **检测到车辆**（置信度 >= 0.05）→ 逐步降低 SR 权重
- **未检测到车辆** → 逐步增加 SR 权重（有上限）
- **连续多次未检测** → 降低更新速率，避免不稳定

调度器维护最近 20 次检测结果的滚动历史，计算平滑检测率，并以乘法方式在 `[0.1, 2.0]` 范围内调整权重。

## 测试与评估

### 单张图像快速测试

```bash
python yolov8_detect_car.py \
    --input /path/to/image.jpg \
    --output /path/to/output/ \
    --model visDrone.pt \
    --conf 0.25
```

### 完整数据集评估

```bash
python utils/enhanced_model_evaluator.py \
    --model_path ./checkpoint/50000.pth \
    --test_data_dir /path/to/test_data/ \
    --output_dir ./evaluation_results/
```

评估指标包括：

| 指标 | 说明 |
|---|---|
| SSIM | 输出图像与真实图像之间的结构相似性 |
| PSNR | 峰值信噪比 |
| MSE | 均方误差 |
| 对比度提升 | 去雾前后亮度标准差变化 |
| 清晰度提升 | 拉普拉斯方差改善程度 |
| 检测率 | 检测到车辆的图像占比 |
| 平均车辆数 | 每张图像的平均检测车辆数量 |

### 有雾 VisDrone 数据集检测测试

```bash
python utils/test_detection_on_hazy_visdrone.py \
    --model_path ./checkpoint/50000.pth \
    --test_data_dir /path/to/visdrone_haze/ \
    --output_dir ./detection_results/
```

## 模型输出

推理阶段，`JointDehazeWithSR` 模型输出三个结果：

| 输出 | 形状 | 说明 |
|---|---|---|
| `sr_img` | `(B, 3, H, W)` | 去雾 + 超分辨率后的 RGB 图像 |
| `depth_pred` | `(B, 1, H, W)` | 预测的深度图，范围 `[0, 1]` |
| `sr_mask` | `(B, 1, H, W)` | 二值掩码，标识高深度（近景）区域 |

最终输出通过掩码融合：`final = sr_img * mask + dehaze_img * (1 - mask)`

## 损失函数

总训练损失：

```
L_total = L_dehaze + w_sr * L_sr + w_depth * L_depth
```

各子损失：

```
L_sub = CharbonnierLoss + 0.8 * (LaplacianLoss + VGGLoss)
```

- **CharbonnierLoss**：`mean(sqrt((x-y)² + ε²))`——鲁棒的 L1 变体
- **LaplacianLoss**：拉普拉斯金字塔差异，用于边缘保持
- **VGG Loss**：使用预训练 VGG16 的感知损失

## YOLO 集成

项目使用 VisDrone 微调后的 YOLOv8 模型（`visDrone.pt`）进行在线车辆检测。YOLO 模型通过 `ultralytics` 加载并设置为评估模式。检测每 100 次训练迭代在超分辨率输出上运行一次，为权重调度器提供反馈。

**检测的车辆类别**（VisDrone 数据集类别）：
- 类别 3：car（轿车）
- 类别 4：van（面包车）
- 类别 5：truck（卡车）
- 类别 8：bus（公交车）

置信度阈值设为 0.05（从默认的 0.25 降低），以提高有雾条件下小目标和部分遮挡车辆的召回率。

## 性能目标参考

| 指标 | 目标 |
|---|---|
| SSIM | > 0.85 |
| PSNR | > 30 dB |
| MSE | < 0.005 |
| 检测率 | > 85% |
| 训练迭代次数 | 50,000 - 100,000 |

## 贡献

欢迎提交 Issue 或 Pull Request。

## 许可证

本项目仅供研究使用。如在研究中引用此代码，请注明原始作者。

## 参考文献

- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
- 大气散射模型：基于去雾文献中的雾气成像模型
- VGG 感知损失：基于 CNN 特征图的感知相似度度量
