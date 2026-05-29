import os
import torch
import cv2
import numpy as np
from PIL import Image
import argparse
from tqdm import tqdm
import json
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict

# 导入现有模块
from nets import JointDehazeWithSR


class HazyVisDroneDetectionTester:
    """在有雾气VisDrone数据集上测试目标检测性能"""
    
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        
        # 加载联合模型
        self.joint_model = self._load_joint_model()
        
        # 加载YOLO检测模型
        self.yolo_model = self._load_yolo_model()
        
        # 测试结果
        self.results = {
            'detection_metrics': {},
            'haze_level_analysis': {},
            'performance_comparison': {}
        }
        
        # VisDrone类别映射
        self.class_names = {
            0: 'person', 1: 'people', 2: 'bicycle', 3: 'car', 4: 'van',
            5: 'truck', 6: 'tricycle', 7: 'awning-tricycle', 8: 'bus', 9: 'motor'
        }
        
        # 车辆类别
        self.vehicle_classes = [3, 4, 5, 8]  # car, van, truck, bus
    
    def _load_joint_model(self):
        """加载联合去雾超分模型"""
        net = JointDehazeWithSR().to(self.device)
        
        if os.path.exists(self.model_path):
            print(f"加载联合模型: {self.model_path}")
            checkpoint = torch.load(self.model_path, map_location=self.device)
            net.load_state_dict(checkpoint, strict=False)
            net.eval()
        else:
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        return net
    
    def _load_yolo_model(self):
        """加载YOLO检测模型"""
        try:
            yolo_model = YOLO('visDrone.pt')
            yolo_model.eval()
            print("YOLO模型加载成功")
            return yolo_model
        except Exception as e:
            print(f"警告: YOLO模型加载失败: {e}")
            return None
    
    def test_single_image(self, original_path, hazy_path, annotation_path=None):
        """测试单张图像"""
        # 读取图像
        original = cv2.imread(original_path)
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        hazy = cv2.imread(hazy_path)
        hazy = cv2.cvtColor(hazy, cv2.COLOR_BGR2RGB)
        
        # 生成深度图
        depth_map = self._generate_simple_depth(hazy.shape[:2])
        
        # 预处理
        original_tensor, hazy_tensor, depth_tensor = self._preprocess_images(
            original, hazy, depth_map
        )
        
        # 联合模型推理
        with torch.no_grad():
            sr_img, depth_pred, sr_mask = self.joint_model(hazy_tensor, depth_tensor)
        
        # 后处理
        sr_img = self._postprocess_image(sr_img)
        
        # 检测结果
        detection_results = {
            'original': self._detect_on_image(original),
            'hazy': self._detect_on_image(hazy),
            'sr': self._detect_on_image(sr_img)
        }
        
        return {
            'sr_image': sr_img,
            'detection_results': detection_results,
            'haze_level': self._estimate_haze_level(hazy_path)
        }
    
    def _preprocess_images(self, original, hazy, depth_map):
        """预处理图像"""
        target_size = (1024, 512)
        
        original_resized = cv2.resize(original, target_size)
        hazy_resized = cv2.resize(hazy, target_size)
        depth_resized = cv2.resize(depth_map, target_size)
        
        # 转换为tensor
        original_tensor = torch.from_numpy(original_resized).permute(2, 0, 1).float() / 255.0
        hazy_tensor = torch.from_numpy(hazy_resized).permute(2, 0, 1).float() / 255.0
        depth_tensor = torch.from_numpy(depth_resized).unsqueeze(0).float()
        
        # 添加batch维度
        original_tensor = original_tensor.unsqueeze(0).to(self.device)
        hazy_tensor = hazy_tensor.unsqueeze(0).to(self.device)
        depth_tensor = depth_tensor.unsqueeze(0).to(self.device)
        
        return original_tensor, hazy_tensor, depth_tensor
    
    def _postprocess_image(self, tensor):
        """后处理图像tensor"""
        img = tensor.squeeze(0).cpu().numpy()
        img = np.transpose(img, (1, 2, 0))
        img = np.clip(img, 0, 1)
        img = (img * 255).astype(np.uint8)
        return img
    
    def _generate_simple_depth(self, img_shape):
        """生成简单深度图"""
        height, width = img_shape
        y, x = np.ogrid[:height, :width]
        center_y, center_x = height / 2, width / 2
        
        distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        max_distance = np.sqrt(center_x**2 + center_y**2)
        depth = distance / max_distance
        
        depth = cv2.GaussianBlur(depth, (15, 15), 3)
        return depth
    
    def _detect_on_image(self, image):
        """在图像上进行目标检测"""
        if self.yolo_model is None:
            return {'detected': False, 'count': 0, 'boxes': [], 'classes': []}
        
        try:
            # 转换为PIL图像
            pil_image = Image.fromarray(image)
            
            # YOLO检测
            results = self.yolo_model(pil_image, conf=0.25)
            
            vehicle_count = 0
            vehicle_boxes = []
            vehicle_classes = []
            
            for r in results:
                if len(r.boxes) > 0:
                    clss = r.boxes.cls.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    boxes = r.boxes.xyxy.cpu().numpy()
                    
                    for i, cls_id in enumerate(clss):
                        if int(cls_id) in self.vehicle_classes:
                            vehicle_count += 1
                            vehicle_boxes.append({
                                'box': boxes[i].tolist(),
                                'class': int(cls_id),
                                'class_name': self.class_names[int(cls_id)],
                                'confidence': float(confs[i])
                            })
                            vehicle_classes.append(int(cls_id))
            
            return {
                'detected': vehicle_count > 0,
                'count': vehicle_count,
                'boxes': vehicle_boxes,
                'classes': vehicle_classes
            }
        except Exception as e:
            print(f"YOLO检测失败: {e}")
            return {'detected': False, 'count': 0, 'boxes': [], 'classes': []}
    
    def _estimate_haze_level(self, hazy_path):
        """估算雾气强度"""
        # 从文件名提取雾气信息
        filename = Path(hazy_path).stem
        if 'light_haze' in filename:
            return 'light'
        elif 'medium_haze' in filename:
            return 'medium'
        elif 'heavy_haze' in filename:
            return 'heavy'
        else:
            return 'unknown'
    
    def test_dataset(self, test_data_dir, output_dir):
        """测试整个数据集"""
        test_data_dir = Path(test_data_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取测试图像
        images_dir = test_data_dir / 'images'
        annotations_dir = test_data_dir / 'annotations'
        
        if not images_dir.exists():
            print(f"错误: 找不到图像目录 {images_dir}")
            return
        
        # 获取所有雾气图像
        haze_images = list(images_dir.glob('*_haze*.jpg')) + list(images_dir.glob('*_haze*.png'))
        
        print(f"开始测试，共 {len(haze_images)} 张图像")
        
        # 按雾气强度分组
        haze_level_results = defaultdict(list)
        all_results = []
        
        for hazy_img_path in tqdm(haze_images, desc="测试图像"):
            # 获取对应的原图路径
            img_name = hazy_img_path.stem.split('_')[0]
            original_path = images_dir / f"{img_name}.jpg"
            
            if not original_path.exists():
                continue
            
            # 测试单张图像
            result = self.test_single_image(str(original_path), str(hazy_img_path))
            
            # 按雾气强度分组
            haze_level = result['haze_level']
            haze_level_results[haze_level].append(result)
            all_results.append(result)
            
            # 保存可视化结果
            self._save_visualization(result, output_dir, img_name, haze_level)
        
        # 分析结果
        self._analyze_results(haze_level_results, all_results)
        
        # 保存测试报告
        self._save_test_report(output_dir)
        
        print(f"测试完成！结果保存在: {output_dir}")
    
    def _save_visualization(self, result, output_dir, img_name, haze_level):
        """保存可视化结果"""
        # 创建雾气强度子目录
        haze_dir = output_dir / haze_level
        haze_dir.mkdir(exist_ok=True)
        
        # 保存超分图像
        sr_img = result['sr_image']
        sr_path = haze_dir / f"{img_name}_sr.jpg"
        cv2.imwrite(str(sr_path), cv2.cvtColor(sr_img, cv2.COLOR_RGB2BGR))
        
        # 保存检测结果信息
        detection_info = result['detection_results']
        info_path = haze_dir / f"{img_name}_detection.json"
        
        with open(info_path, 'w') as f:
            json.dump(detection_info, f, indent=2)
    
    def _analyze_results(self, haze_level_results, all_results):
        """分析测试结果"""
        # 按雾气强度分析
        for haze_level, results in haze_level_results.items():
            self._analyze_haze_level(haze_level, results)
        
        # 整体分析
        self._analyze_overall_performance(all_results)
    
    def _analyze_haze_level(self, haze_level, results):
        """分析特定雾气强度的性能"""
        # 统计检测结果
        original_detections = [r['detection_results']['original']['detected'] for r in results]
        hazy_detections = [r['detection_results']['hazy']['detected'] for r in results]
        sr_detections = [r['detection_results']['sr']['detected'] for r in results]
        
        # 计算检测率
        original_rate = sum(original_detections) / len(original_detections) if original_detections else 0
        hazy_rate = sum(hazy_detections) / len(hazy_detections) if hazy_detections else 0
        sr_rate = sum(sr_detections) / len(sr_detections) if sr_detections else 0
        
        # 计算平均车辆数
        original_counts = [r['detection_results']['original']['count'] for r in results]
        hazy_counts = [r['detection_results']['hazy']['count'] for r in results]
        sr_counts = [r['detection_results']['sr']['count'] for r in results]
        
        avg_original = np.mean(original_counts) if original_counts else 0
        avg_hazy = np.mean(hazy_counts) if hazy_counts else 0
        avg_sr = np.mean(sr_counts) if sr_counts else 0
        
        # 计算平均置信度
        def get_avg_confidence(results, key):
            confidences = []
            for r in results:
                boxes = r['detection_results'][key]['boxes']
                if boxes:
                    confidences.extend([box['confidence'] for box in boxes])
            return np.mean(confidences) if confidences else 0
        
        avg_conf_original = get_avg_confidence(results, 'original')
        avg_conf_hazy = get_avg_confidence(results, 'hazy')
        avg_conf_sr = get_avg_confidence(results, 'sr')
        
        self.results['haze_level_analysis'][haze_level] = {
            'detection_rate': {
                'original': original_rate,
                'hazy': hazy_rate,
                'sr': sr_rate
            },
            'avg_vehicle_count': {
                'original': avg_original,
                'hazy': avg_hazy,
                'sr': avg_sr
            },
            'avg_confidence': {
                'original': avg_conf_original,
                'hazy': avg_conf_hazy,
                'sr': avg_conf_sr
            },
            'improvement': {
                'detection_rate': sr_rate - hazy_rate,
                'vehicle_count': avg_sr - avg_hazy,
                'confidence': avg_conf_sr - avg_conf_hazy
            }
        }
    
    def _analyze_overall_performance(self, all_results):
        """分析整体性能"""
        # 计算整体统计
        total_images = len(all_results)
        
        # 检测率统计
        original_detected = sum(1 for r in all_results if r['detection_results']['original']['detected'])
        hazy_detected = sum(1 for r in all_results if r['detection_results']['hazy']['detected'])
        sr_detected = sum(1 for r in all_results if r['detection_results']['sr']['detected'])
        
        # 车辆数统计
        total_original_vehicles = sum(r['detection_results']['original']['count'] for r in all_results)
        total_hazy_vehicles = sum(r['detection_results']['hazy']['count'] for r in all_results)
        total_sr_vehicles = sum(r['detection_results']['sr']['count'] for r in all_results)
        
        self.results['detection_metrics'] = {
            'total_images': total_images,
            'detection_rate': {
                'original': original_detected / total_images,
                'hazy': hazy_detected / total_images,
                'sr': sr_detected / total_images
            },
            'total_vehicles': {
                'original': total_original_vehicles,
                'hazy': total_hazy_vehicles,
                'sr': total_sr_vehicles
            },
            'avg_vehicles_per_image': {
                'original': total_original_vehicles / total_images,
                'hazy': total_hazy_vehicles / total_images,
                'sr': total_sr_vehicles / total_images
            }
        }
    
    def _save_test_report(self, output_dir):
        """保存测试报告"""
        report_path = output_dir / 'detection_test_report.json'
        
        with open(report_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        # 打印结果摘要
        print("\n=== 检测性能测试结果 ===")
        
        # 整体性能
        metrics = self.results['detection_metrics']
        print(f"总图像数: {metrics['total_images']}")
        print(f"\n检测率:")
        print(f"  原图: {metrics['detection_rate']['original']:.2%}")
        print(f"  雾气图: {metrics['detection_rate']['hazy']:.2%}")
        print(f"  超分图: {metrics['detection_rate']['sr']:.2%}")
        
        print(f"\n平均每张图像车辆数:")
        print(f"  原图: {metrics['avg_vehicles_per_image']['original']:.2f}")
        print(f"  雾气图: {metrics['avg_vehicles_per_image']['hazy']:.2f}")
        print(f"  超分图: {metrics['avg_vehicles_per_image']['sr']:.2f}")
        
        # 按雾气强度分析
        print(f"\n按雾气强度分析:")
        for haze_level, analysis in self.results['haze_level_analysis'].items():
            print(f"\n{haze_level} 雾气:")
            print(f"  检测率提升: {analysis['improvement']['detection_rate']:.2%}")
            print(f"  车辆数提升: {analysis['improvement']['vehicle_count']:.2f}")
            print(f"  置信度提升: {analysis['improvement']['confidence']:.3f}")


def main():
    parser = argparse.ArgumentParser(description='在有雾气VisDrone数据集上测试目标检测性能')
    parser.add_argument('--model_path', type=str, required=True,
                       help='训练好的联合模型路径')
    parser.add_argument('--test_data_dir', type=str, required=True,
                       help='有雾气VisDrone数据集目录')
    parser.add_argument('--output_dir', type=str, default='./detection_test_results',
                       help='测试结果输出目录')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备类型 (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 创建测试器
    tester = HazyVisDroneDetectionTester(args.model_path, args.device)
    
    # 开始测试
    tester.test_dataset(args.test_data_dir, args.output_dir)


if __name__ == '__main__':
    main() 