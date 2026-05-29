# 模型性能测试指南

本指南介绍如何测试训练完成的模型性能，包括去雾、超分和目标检测等指标。

## 测试脚本说明

### 1. **test_model_performance.py** - 完整性能测试
- 测试整个数据集的性能
- 计算SSIM、PSNR、MSE等图像质量指标
- 评估目标检测性能
- 生成详细的测试报告

### 2. **quick_test.py** - 快速测试
- 测试单张图像
- 快速验证模型效果
- 生成可视化结果

## 使用方法

### 快速测试单张图像

```bash
# 测试单张图像
python quick_test.py \
    --model_path ./checkpoint/50000.pth \
    --input_image /path/to/test/image.jpg \
    --output_dir ./quick_test_results
```

### 完整数据集测试

```bash
# 测试整个数据集
python test_model_performance.py \
    --model_path ./checkpoint/50000.pth \
    --test_data_dir /Users/liuenze/Downloads/visdrone2019/VisDrone2019-DET-train/hazy \
    --output_dir ./test_results \
    --device cuda
```

## 测试指标说明

### 1. **图像质量指标**

#### SSIM (结构相似性指数)
- **范围**: 0-1，越接近1越好
- **含义**: 衡量图像结构相似性
- **标准**: > 0.8 为优秀，> 0.6 为良好

#### PSNR (峰值信噪比)
- **范围**: 通常20-40dB
- **含义**: 衡量图像质量，数值越高越好
- **标准**: > 30dB 为优秀，> 25dB 为良好

#### MSE (均方误差)
- **范围**: 0-∞，越接近0越好
- **含义**: 衡量像素级误差
- **标准**: < 0.01 为优秀，< 0.05 为良好

### 2. **目标检测指标**

#### 检测率
- **计算**: 检测到车辆的图像数 / 总图像数
- **标准**: > 80% 为优秀，> 60% 为良好

#### 平均车辆数
- **计算**: 所有图像检测到的车辆总数 / 图像总数
- **标准**: 根据数据集特点评估

## 测试数据准备

### 1. **VisDrone数据集测试**
```bash
# 使用添加雾气后的VisDrone数据集
python test_model_performance.py \
    --model_path ./checkpoint/50000.pth \
    --test_data_dir /Users/liuenze/Downloads/visdrone2019/VisDrone2019-DET-train/hazy \
    --output_dir ./visdrone_test_results
```

### 2. **SYNTHEIC数据集测试**
```bash
# 使用原始合成数据集
python test_model_performance.py \
    --model_path ./checkpoint/50000.pth \
    --test_data_dir ./SYNTHEIC \
    --output_dir ./syntheic_test_results
```

## 输出结果

### 1. **可视化结果**
- `original.jpg`: 原图
- `super_resolution.jpg`: 超分结果
- `depth_prediction.jpg`: 深度预测

### 2. **测试报告**
- `test_report.json`: 详细的测试指标
- 控制台输出: 测试结果摘要

### 3. **报告示例**
```
=== 测试结果摘要 ===
超分质量:
  平均SSIM: 0.8234
  平均PSNR: 28.45 dB
  平均MSE: 0.0034
目标检测:
  检测率: 75.6%
  平均车辆数: 1.23
  检测到车辆的图像: 1234/1632
```

## 性能评估标准

### 优秀性能
- **SSIM**: > 0.85
- **PSNR**: > 30dB
- **MSE**: < 0.005
- **检测率**: > 85%

### 良好性能
- **SSIM**: > 0.75
- **PSNR**: > 25dB
- **MSE**: < 0.01
- **检测率**: > 70%

### 一般性能
- **SSIM**: > 0.65
- **PSNR**: > 20dB
- **MSE**: < 0.02
- **检测率**: > 50%

## 故障排除

### 1. **模型加载失败**
```bash
# 检查模型文件是否存在
ls -la ./checkpoint/50000.pth

# 检查模型文件大小
du -h ./checkpoint/50000.pth
```

### 2. **CUDA内存不足**
```bash
# 使用CPU测试
python test_model_performance.py \
    --model_path ./checkpoint/50000.pth \
    --test_data_dir ./test_data \
    --device cpu
```

### 3. **YOLO模型加载失败**
- 确保 `visDrone.pt` 文件存在
- 检查 `ultralytics` 库是否正确安装
- 可以跳过YOLO检测，只测试图像质量

### 4. **数据集路径错误**
```bash
# 检查数据集结构
ls -la /path/to/dataset/
# 应该包含 images/ 和 annotations/ 目录
```

## 高级测试

### 1. **批量测试**
```bash
# 测试多个模型
for model in ./checkpoint/*.pth; do
    echo "测试模型: $model"
    python test_model_performance.py \
        --model_path "$model" \
        --test_data_dir ./test_data \
        --output_dir "./results_$(basename $model .pth)"
done
```

### 2. **对比测试**
```bash
# 对比不同模型的性能
python compare_models.py \
    --models ./checkpoint/model1.pth,./checkpoint/model2.pth \
    --test_data_dir ./test_data \
    --output_dir ./comparison_results
```

## 注意事项

1. **内存管理**: 根据GPU内存调整batch_size
2. **数据格式**: 确保图像格式正确 (jpg/png)
3. **模型版本**: 确保模型与代码版本兼容
4. **依赖库**: 安装所需的依赖库
5. **结果保存**: 定期备份测试结果

## 扩展功能

1. **可视化增强**: 添加更多可视化选项
2. **指标扩展**: 添加更多评估指标
3. **自动化测试**: 创建自动化测试流程
4. **性能优化**: 优化测试速度和内存使用 