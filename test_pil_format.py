import os
import torch
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from ultralytics import YOLO

def test_pil_format_conversion():
    """测试PIL格式转换问题"""
    
    print("="*60)
    print("PIL格式转换问题分析")
    print("="*60)
    
    # 测试图像
    test_image_path = './SYNTHEIC/original/0001/0001_0001.jpg'
    if not os.path.exists(test_image_path):
        print(f"❌ 测试图像不存在: {test_image_path}")
        return
    
    # 读取图像
    img = cv2.imread(test_image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    print(f"原始图像信息:")
    print(f"  尺寸: {img.shape}")
    print(f"  数据类型: {img.dtype}")
    print(f"  数值范围: [{img.min()}, {img.max()}]")
    
    # 测试不同的PIL转换方法
    print("\n" + "="*40)
    print("测试不同的PIL转换方法")
    print("="*40)
    
    # 方法1: 直接转换
    print("\n方法1: 直接转换")
    try:
        pil_img1 = Image.fromarray(img)
        print(f"✅ 直接转换成功")
        print(f"  尺寸: {pil_img1.size}")
        print(f"  模式: {pil_img1.mode}")
    except Exception as e:
        print(f"❌ 直接转换失败: {e}")
    
    # 方法2: 使用torchvision.transforms
    print("\n方法2: 使用torchvision.transforms")
    try:
        to_pil = transforms.ToPILImage()
        # 转换为tensor
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        pil_img2 = to_pil(img_tensor)
        print(f"✅ torchvision转换成功")
        print(f"  尺寸: {pil_img2.size}")
        print(f"  模式: {pil_img2.mode}")
    except Exception as e:
        print(f"❌ torchvision转换失败: {e}")
    
    # 方法3: 模拟训练时的tensor格式
    print("\n方法3: 模拟训练时的tensor格式")
    try:
        # 模拟sr_img (训练时的超分图像tensor)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        sr_img = torch.from_numpy(img).float() / 255.0
        sr_img = sr_img.permute(2, 0, 1).unsqueeze(0).to(device)  # (1, 3, H, W)
        
        print(f"  原始tensor信息:")
        print(f"    形状: {sr_img.shape}")
        print(f"    数值范围: [{sr_img.min():.3f}, {sr_img.max():.3f}]")
        print(f"    设备: {sr_img.device}")
        
        # 转换为PIL
        sr_img_np = sr_img.squeeze(0).cpu().numpy()
        sr_img_uint8 = (sr_img_np * 255).astype(np.uint8)
        sr_img_uint8 = np.transpose(sr_img_uint8, (1, 2, 0))
        pil_img3 = Image.fromarray(sr_img_uint8)
        
        print(f"✅ 训练格式转换成功")
        print(f"  尺寸: {pil_img3.size}")
        print(f"  模式: {pil_img3.mode}")
    except Exception as e:
        print(f"❌ 训练格式转换失败: {e}")
    
    # 测试YOLO检测效果
    print("\n" + "="*40)
    print("测试YOLO检测效果")
    print("="*40)
    
    try:
        yolo_model = YOLO('visDrone.pt')
        
        # 测试不同PIL图像的检测效果
        test_images = [
            ("直接转换", pil_img1),
            ("torchvision转换", pil_img2),
            ("训练格式转换", pil_img3)
        ]
        
        for name, pil_img in test_images:
            print(f"\n{name}:")
            try:
                results = yolo_model(pil_img, conf=0.05)
                total_detections = sum(len(r.boxes) for r in results)
                vehicle_detections = 0
                vehicle_classes = [3, 4, 5, 8]
                
                for r in results:
                    if len(r.boxes) > 0:
                        clss = r.boxes.cls.cpu().numpy()
                        for cls_id in clss:
                            if int(cls_id) in vehicle_classes:
                                vehicle_detections += 1
                
                print(f"  总检测: {total_detections}, 车辆: {vehicle_detections}")
                
                if vehicle_detections > 0:
                    print(f"  检测详情:")
                    for r in results:
                        if len(r.boxes) > 0:
                            clss = r.boxes.cls.cpu().numpy()
                            confs = r.boxes.conf.cpu().numpy()
                            for i, (cls_id, conf) in enumerate(zip(clss, confs)):
                                if int(cls_id) in vehicle_classes:
                                    print(f"    车辆{i+1}: 类别{int(cls_id)}, 置信度{conf:.3f}")
                
            except Exception as e:
                print(f"  检测失败: {e}")
    
    except Exception as e:
        print(f"❌ YOLO模型加载失败: {e}")
    
    # 分析PIL格式问题
    print("\n" + "="*40)
    print("PIL格式问题分析")
    print("="*40)
    
    print("\n可能的问题:")
    print("1. 数值范围问题: tensor可能不在[0,1]范围内")
    print("2. 数据类型问题: 需要转换为uint8")
    print("3. 通道顺序问题: (C,H,W)需要转换为(H,W,C)")
    print("4. 设备问题: tensor可能在GPU上，需要转到CPU")
    print("5. 维度问题: 需要移除batch维度")
    
    print("\n修复建议:")
    print("1. 确保数值范围在[0,1]之间")
    print("2. 正确转换通道顺序")
    print("3. 转换为uint8格式")
    print("4. 处理设备转换")
    print("5. 添加异常处理")

if __name__ == '__main__':
    test_pil_format_conversion() 