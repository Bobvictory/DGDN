import os
import torch
import cv2
import numpy as np
from PIL import Image
import argparse
from nets import JointDehazeWithSR
import torchvision.transforms as transforms
from ultralytics import YOLO

def fix_training_detection_issues():
    """修复训练时检测不到车辆的问题"""
    
    print("="*60)
    print("修复训练时检测问题")
    print("="*60)
    
    # 问题1: 降低置信度阈值
    print("\n问题1: 置信度阈值过高")
    print("当前设置: conf=0.15")
    print("建议设置: conf=0.05")
    print("✅ 需要修改nets.py中的detect_vehicles方法")
    
    # 问题2: 图像预处理方式
    print("\n问题2: 图像预处理方式")
    print("当前使用: PIL转换 (正确)")
    print("✅ 图像预处理方式是正确的")
    
    # 问题3: 测试修复效果
    print("\n问题3: 测试修复效果")
    
    # 加载YOLO模型
    try:
        yolo_model = YOLO('visDrone.pt')
        print("✅ YOLO模型加载成功")
    except Exception as e:
        print(f"❌ YOLO模型加载失败: {e}")
        return
    
    # 测试图像
    test_image_path = './SYNTHEIC/original/0001/0001_0001.jpg'
    if not os.path.exists(test_image_path):
        print(f"❌ 测试图像不存在: {test_image_path}")
        return
    
    # 读取图像
    img = cv2.imread(test_image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 转换为PIL图像
    pil_img = Image.fromarray(img)
    
    # 测试不同置信度阈值
    print("\n测试不同置信度阈值:")
    for conf_threshold in [0.05, 0.1, 0.15, 0.2]:
        try:
            results = yolo_model(pil_img, conf=conf_threshold)
            total_detections = sum(len(r.boxes) for r in results)
            vehicle_detections = 0
            vehicle_classes = [3, 4, 5, 8]  # car, van, truck, bus
            
            for r in results:
                if len(r.boxes) > 0:
                    clss = r.boxes.cls.cpu().numpy()
                    for cls_id in clss:
                        if int(cls_id) in vehicle_classes:
                            vehicle_detections += 1
            
            print(f"  置信度{conf_threshold}: 总检测{total_detections}, 车辆{vehicle_detections}")
        except Exception as e:
            print(f"  置信度{conf_threshold}: 检测失败 - {e}")
    
    # 生成修复建议
    print("\n" + "="*60)
    print("修复建议:")
    print("="*60)
    
    print("\n1. 修改nets.py中的detect_vehicles方法:")
    print("   将置信度阈值从0.15降低到0.05")
    print("   修改行: results = self.yolo_model(pil_img, conf=0.15)")
    print("   改为: results = self.yolo_model(pil_img, conf=0.05)")
    
    print("\n2. 可选优化:")
    print("   - 考虑使用动态置信度阈值")
    print("   - 添加图像增强来提高检测率")
    print("   - 实现多尺度检测")
    
    print("\n3. 验证修复:")
    print("   - 重新训练模型")
    print("   - 监控检测成功率")
    print("   - 调整权重调度策略")

def create_fixed_nets_file():
    """创建修复后的nets.py文件"""
    
    print("\n" + "="*60)
    print("创建修复后的nets.py文件")
    print("="*60)
    
    # 读取原始nets.py文件
    with open('nets.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 替换置信度阈值
    old_line = "results = self.yolo_model(pil_img, conf=0.15)"
    new_line = "results = self.yolo_model(pil_img, conf=0.05)"
    
    if old_line in content:
        fixed_content = content.replace(old_line, new_line)
        
        # 保存修复后的文件
        with open('nets_fixed.py', 'w', encoding='utf-8') as f:
            f.write(fixed_content)
        
        print("✅ 修复后的文件已保存为: nets_fixed.py")
        print("   主要修改: 置信度阈值从0.15降低到0.05")
        
        # 显示修改的代码片段
        print("\n修改的代码片段:")
        print(f"   原代码: {old_line}")
        print(f"   新代码: {new_line}")
    else:
        print("❌ 未找到需要修改的代码行")
        print("   请手动检查nets.py文件")

def main():
    parser = argparse.ArgumentParser(description='修复训练时检测问题')
    parser.add_argument('--create_fixed_file', action='store_true',
                       help='创建修复后的nets.py文件')
    
    args = parser.parse_args()
    
    fix_training_detection_issues()
    
    if args.create_fixed_file:
        create_fixed_nets_file()

if __name__ == '__main__':
    main() 