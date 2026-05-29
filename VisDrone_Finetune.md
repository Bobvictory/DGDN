# VisDrone数据集微调指南

## 概述

本指南介绍如何在VisDrone数据集上微调预训练的联合去雾超分模型，特别针对汽车数量较少的情况。微调策略是冻结去雾模块，只训练超分和目标识别模块。

## 流程步骤

### 1. 准备VisDrone数据集

首先使用雾气生成器为VisDrone数据集添加人工雾气：

```bash
# 为VisDrone数据集添加雾气
python haze_generator.py \
    --visdrone_root /path/to/visdrone/dataset \
    --output_root /path/to/visdrone_haze \
    --split train
```

这将生成包含多种雾气强度的VisDrone数据集。

### 2. 完成主模型训练

在SYNTHEIC数据集上完成完整的联合训练：

```bash
# 训练完整模型
python train.py --iter_num 50000
```

### 3. 微调超分和目标识别模块

使用预训练模型在VisDrone数据集上微调：

```bash
# 微调训练
python finetune_visdrone.py \
    --visdrone_root /path/to/visdrone_haze \
    --pretrained_path ./checkpoint/50000.pth \
    --checkpoint ./finetune_checkpoint \
    --batch_size 4 \
    --lr 1e-4 \
    --epochs 20
```

## 微调策略详解

### 冻结模块
- **去雾模块 (DehazeNet)**: 完全冻结，保持预训练的去雾能力
- **深度预测分支**: 冻结，避免深度预测影响超分训练
- **超分模块**: 可训练，适应VisDrone数据集的超分需求
- **YOLO检测模块**: 可训练，提高在VisDrone上的目标检测性能

### 训练损失
微调时只计算超分相关损失：
```python
loss_sr = sr_loss(sr_img, original) + 0.8 * (lapl_loss(sr_img, original) + vgg_loss(sr_img, original))
```

### 数据流程
1. 输入VisDrone雾气图像
2. 使用冻结的去雾模块生成去雾图像
3. 使用可训练的超分模块生成超分图像
4. 计算超分损失并反向传播

## 参数说明

### haze_generator.py 参数
- `--visdrone_root`: VisDrone数据集根目录
- `--output_root`: 输出目录
- `--split`: 数据分割 (train/val/test)

### finetune_visdrone.py 参数
- `--visdrone_root`: 添加雾气后的VisDrone数据集路径
- `--pretrained_path`: 预训练模型路径
- `--checkpoint`: 检查点保存目录
- `--batch_size`: 批次大小 (默认: 4)
- `--lr`: 学习率 (默认: 1e-4)
- `--epochs`: 训练轮数 (默认: 20)
- `--img_size`: 图像尺寸 (默认: [1024, 512])

## 优势分析

### 1. 解决汽车数量少的问题
- 使用VisDrone数据集，包含更多真实场景的车辆
- 通过标注信息生成更准确的深度图
- 提高模型在真实场景的泛化能力

### 2. 保持去雾能力
- 冻结去雾模块，保持预训练的去雾性能
- 避免在汽车较少的数据集上破坏去雾能力
- 确保模型在有雾环境下的稳定性

### 3. 提升超分性能
- 专注于超分模块的训练
- 适应VisDrone数据集的图像特征
- 提高超分质量

### 4. 增强目标检测
- 微调YOLO检测模块
- 提高在VisDrone数据集上的检测精度
- 改善车辆检测性能

## 预期效果

### 训练前
- 在SYNTHEIC数据集上训练，汽车数量有限
- 模型可能过拟合到合成数据
- 在真实场景中表现可能不佳

### 微调后
- 在VisDrone数据集上表现更好
- 超分质量显著提升
- 目标检测精度提高
- 保持去雾能力

## 注意事项

1. **数据准备**: 确保VisDrone数据集格式正确
2. **内存管理**: 根据GPU内存调整batch_size
3. **学习率**: 微调时使用较小的学习率
4. **检查点**: 定期保存检查点，避免训练中断
5. **验证**: 在验证集上评估微调效果

## 故障排除

### 常见问题
1. **CUDA内存不足**: 减小batch_size或图像尺寸
2. **数据加载错误**: 检查数据集路径和格式
3. **模型加载失败**: 确认预训练模型路径正确
4. **训练不收敛**: 调整学习率或增加训练轮数

### 调试建议
- 使用小数据集测试流程
- 检查数据加载和模型前向传播
- 监控损失变化趋势
- 保存中间结果进行可视化

## 扩展建议

1. **多尺度训练**: 使用不同图像尺寸进行训练
2. **数据增强**: 添加更多数据增强策略
3. **损失权重**: 调整不同损失项的权重
4. **模型集成**: 使用多个微调模型进行集成
5. **在线评估**: 添加在线评估指标 