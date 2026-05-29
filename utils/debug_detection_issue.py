import os
import torch
import cv2
import numpy as np
from PIL import Image
import argparse
from nets import JointDehazeWithSR
import torchvision.transforms as transforms
from ultralytics import YOLO
# import matplotlib.pyplot as plt  # 移除这行，因为NumPy版本兼容性问题

def debug_detection_step_by_step(model_path, test_image_path, output_dir):
    """逐步调试检测问题"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*60)
    print("开始逐步调试YOLO检测问题")
    print("="*60)
    
    # 步骤1: 加载模型
    print("\n步骤1: 加载模型")
    try:
        # 暂时跳过联合模型加载，因为YOLO配置文件问题
        print("⚠️  跳过联合模型加载（YOLO配置文件问题），仅使用YOLO模型进行检测")
        net = None
    except Exception as e:
        print(f"❌ 联合模型加载失败: {e}")
        return
    
    # 步骤2: 加载YOLO模型
    print("\n步骤2: 加载YOLO模型")
    try:
        yolo_model = YOLO('visDrone.pt')
        print("✅ YOLO模型加载成功")
    except Exception as e:
        print(f"❌ YOLO模型加载失败: {e}")
        return
    
    # 步骤3: 读取测试图像
    print(f"\n步骤3: 读取测试图像 - {test_image_path}")
    try:
        img = cv2.imread(test_image_path)
        if img is None:
            print(f"❌ 无法读取图像: {test_image_path}")
            return
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print(f"✅ 图像读取成功，尺寸: {img.shape}")
    except Exception as e:
        print(f"❌ 图像读取失败: {e}")
        return
    
    # 步骤4: 生成深度图
    print("\n步骤4: 生成深度图")
    try:
        h, w = img.shape[:2]
        y, x = np.ogrid[:h, :w]
        center_y, center_x = h / 2, w / 2
        distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        max_distance = np.sqrt(center_x**2 + center_y**2)
        depth_map = distance / max_distance
        depth_map = cv2.GaussianBlur(depth_map, (15, 15), 3)
        print(f"✅ 深度图生成成功，尺寸: {depth_map.shape}")
    except Exception as e:
        print(f"❌ 深度图生成失败: {e}")
        return
    
    # 步骤5: 图像预处理
    print("\n步骤5: 图像预处理")
    try:
        target_size = (1024, 512)
        img_resized = cv2.resize(img, target_size)
        depth_resized = cv2.resize(depth_map, target_size)
        
        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        depth_tensor = torch.from_numpy(depth_resized).unsqueeze(0).float()
        
        img_tensor = img_tensor.unsqueeze(0).to(device)
        depth_tensor = depth_tensor.unsqueeze(0).to(device)
        
        print(f"✅ 预处理成功")
        print(f"   图像tensor形状: {img_tensor.shape}")
        print(f"   深度tensor形状: {depth_tensor.shape}")
        print(f"   数值范围: [{img_tensor.min():.3f}, {img_tensor.max():.3f}]")
    except Exception as e:
        print(f"❌ 预处理失败: {e}")
        return
    
    # 步骤6: 模型推理
    print("\n步骤6: 模型推理")
    try:
        if net is not None:
            with torch.no_grad():
                sr_img, depth_pred, sr_mask = net(img_tensor, depth_tensor)
            
            print(f"✅ 模型推理成功")
            print(f"   超分图像tensor形状: {sr_img.shape}")
            print(f"   数值范围: [{sr_img.min():.3f}, {sr_img.max():.3f}]")
        else:
            print("⚠️  跳过联合模型推理（net为None）")
            sr_img_uint8 = img_resized  # 使用调整大小后的图像
    except Exception as e:
        print(f"❌ 模型推理失败: {e}")
        return
    
    # 步骤7: 后处理
    print("\n步骤7: 后处理")
    try:
        if net is not None:
            sr_img_np = sr_img.squeeze(0).cpu().numpy()
            sr_img_np = np.transpose(sr_img_np, (1, 2, 0))
            sr_img_np = np.clip(sr_img_np, 0, 1)
            sr_img_uint8 = (sr_img_np * 255).astype(np.uint8)
        else:
            sr_img_uint8 = img_resized  # 使用调整大小后的图像
        
        print(f"✅ 后处理成功")
        print(f"   处理图像numpy形状: {sr_img_uint8.shape}")
        print(f"   数值范围: [{sr_img_uint8.min()}, {sr_img_uint8.max()}]")
    except Exception as e:
        print(f"❌ 后处理失败: {e}")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 步骤8: 保存调试图片
    print("\n步骤8: 保存调试图片")
    try:
        # 保存原始图片
        cv2.imwrite(os.path.join(output_dir, '01_original.jpg'), 
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        # 保存调整大小后的图片
        cv2.imwrite(os.path.join(output_dir, '02_resized.jpg'), 
                    cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR))
        
        # 保存处理后的图片
        if net is not None:
            cv2.imwrite(os.path.join(output_dir, '03_super_resolution.jpg'), 
                        cv2.cvtColor(sr_img_uint8, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(os.path.join(output_dir, '03_processed.jpg'), 
                        cv2.cvtColor(sr_img_uint8, cv2.COLOR_RGB2BGR))
        
        print(f"✅ 调试图片保存成功: {output_dir}")
    except Exception as e:
        print(f"❌ 保存调试图片失败: {e}")
    
    # 步骤9: 测试不同检测方法
    print("\n步骤9: 测试不同检测方法")
    
    # 方法1: 原始图片检测
    print("\n方法1: 原始图片检测")
    try:
        results_original = yolo_model(img, conf=0.15)
        print(f"   检测结果数量: {len(results_original)}")
        total_detections = sum(len(r.boxes) for r in results_original)
        print(f"   总检测框数量: {total_detections}")
        
        if total_detections > 0:
            for i, r in enumerate(results_original):
                if len(r.boxes) > 0:
                    clss = r.boxes.cls.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    for j, (cls_id, conf) in enumerate(zip(clss, confs)):
                        print(f"     检测{j}: 类别{int(cls_id)}, 置信度{conf:.3f}")
        else:
            print("   ❌ 未检测到任何目标")
    except Exception as e:
        print(f"   ❌ 原始图片检测失败: {e}")
    
    # 方法2: 调整大小后图片检测
    print("\n方法2: 调整大小后图片检测")
    try:
        results_resized = yolo_model(img_resized, conf=0.15)
        print(f"   检测结果数量: {len(results_resized)}")
        total_detections = sum(len(r.boxes) for r in results_resized)
        print(f"   总检测框数量: {total_detections}")
        
        if total_detections > 0:
            for i, r in enumerate(results_resized):
                if len(r.boxes) > 0:
                    clss = r.boxes.cls.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    for j, (cls_id, conf) in enumerate(zip(clss, confs)):
                        print(f"     检测{j}: 类别{int(cls_id)}, 置信度{conf:.3f}")
        else:
            print("   ❌ 未检测到任何目标")
    except Exception as e:
        print(f"   ❌ 调整大小后检测失败: {e}")
    
    # 方法3: 超分后图片检测
    print("\n方法3: 超分后图片检测")
    try:
        results_sr = yolo_model(sr_img_uint8, conf=0.15)
        print(f"   检测结果数量: {len(results_sr)}")
        total_detections = sum(len(r.boxes) for r in results_sr)
        print(f"   总检测框数量: {total_detections}")
        
        if total_detections > 0:
            for i, r in enumerate(results_sr):
                if len(r.boxes) > 0:
                    clss = r.boxes.cls.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    for j, (cls_id, conf) in enumerate(zip(clss, confs)):
                        print(f"     检测{j}: 类别{int(cls_id)}, 置信度{conf:.3f}")
        else:
            print("   ❌ 未检测到任何目标")
    except Exception as e:
        print(f"   ❌ 超分后检测失败: {e}")
    
    # 方法4: 模拟训练时的检测过程
    print("\n方法4: 模拟训练时检测过程")
    try:
        # 转换为PIL图像
        to_pil = transforms.ToPILImage()
        if net is not None:
            sr_tensor = torch.from_numpy(sr_img_np).permute(2, 0, 1).float()
        else:
            # 使用调整大小后的图像
            sr_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        pil_img = to_pil(sr_tensor)
        
        # 保存PIL转换后的图片
        pil_path = os.path.join(output_dir, '04_pil_converted.jpg')
        pil_img.save(pil_path)
        
        # YOLO检测
        results_pil = yolo_model(pil_img, conf=0.15)
        print(f"   检测结果数量: {len(results_pil)}")
        total_detections = sum(len(r.boxes) for r in results_pil)
        print(f"   总检测框数量: {total_detections}")
        
        if total_detections > 0:
            for i, r in enumerate(results_pil):
                if len(r.boxes) > 0:
                    clss = r.boxes.cls.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    for j, (cls_id, conf) in enumerate(zip(clss, confs)):
                        print(f"     检测{j}: 类别{int(cls_id)}, 置信度{conf:.3f}")
        else:
            print("   ❌ 未检测到任何目标")
    except Exception as e:
        print(f"   ❌ PIL转换检测失败: {e}")
    
    # 步骤10: 测试不同置信度阈值
    print("\n步骤10: 测试不同置信度阈值")
    try:
        for conf_threshold in [0.05, 0.1, 0.15, 0.2, 0.25]:
            results_conf = yolo_model(img, conf=conf_threshold)
            total_detections = sum(len(r.boxes) for r in results_conf)
            vehicle_detections = 0
            vehicle_classes = [3, 4, 5, 8]  # car, van, truck, bus
            
            for r in results_conf:
                if len(r.boxes) > 0:
                    clss = r.boxes.cls.cpu().numpy()
                    for cls_id in clss:
                        if int(cls_id) in vehicle_classes:
                            vehicle_detections += 1
            
            print(f"   置信度{conf_threshold}: 总检测{total_detections}, 车辆{vehicle_detections}")
    except Exception as e:
        print(f"   ❌ 置信度测试失败: {e}")
    
    # 步骤11: 检查图片质量
    print("\n步骤11: 检查图片质量")
    try:
        # 计算图片统计信息
        def analyze_image(img, name):
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            print(f"   {name}:")
            print(f"     尺寸: {img.shape}")
            print(f"     亮度: {np.mean(gray):.1f}")
            print(f"     对比度: {np.std(gray):.1f}")
            print(f"     动态范围: [{gray.min()}, {gray.max()}]")
        
        analyze_image(img, "原始图片")
        analyze_image(img_resized, "调整大小后")
        analyze_image(sr_img_uint8, "超分后")
        
    except Exception as e:
        print(f"   ❌ 图片质量分析失败: {e}")
    
    print("\n" + "="*60)
    print("调试完成！请检查以下内容：")
    print("1. 查看保存的调试图片")
    print("2. 对比不同检测方法的结果")
    print("3. 检查置信度阈值的影响")
    print("4. 分析图片质量变化")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description='逐步调试YOLO检测问题')
    parser.add_argument('--model_path', type=str, required=True,
                       help='训练好的模型路径')
    parser.add_argument('--test_image', type=str, required=True,
                       help='测试图像路径')
    parser.add_argument('--output_dir', type=str, default='./debug_results',
                       help='调试结果输出目录')
    
    args = parser.parse_args()
    
    debug_detection_step_by_step(args.model_path, args.test_image, args.output_dir)

if __name__ == '__main__':
    main() 