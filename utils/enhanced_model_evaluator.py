import os
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import argparse
from tqdm import tqdm
import json
from pathlib import Path
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.feature import local_binary_pattern
from ultralytics import YOLO
import time
from collections import defaultdict

# 导入现有模块
from nets import JointDehazeWithSR


class EnhancedModelEvaluator:
    """增强版模型评估器 - 包含论文中的所有测量标准"""
    
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        
        # 加载模型
        self.joint_model = self._load_joint_model()
        self.yolo_model = self._load_yolo_model()
        
        # 评估结果
        self.results = {
            'dehaze_metrics': {},
            'sr_metrics': {},
            'detection_metrics': {},
            'efficiency_metrics': {},
            'comprehensive_metrics': {}
        }
        
        # VisDrone类别映射
        self.class_names = {
            0: 'person', 1: 'people', 2: 'bicycle', 3: 'car', 4: 'van',
            5: 'truck', 6: 'tricycle', 7: 'awning-tricycle', 8: 'bus', 9: 'motor'
        }
        self.vehicle_classes = [3, 4, 5, 8]  # car, van, truck, bus
    
    def _load_joint_model(self):
        """加载联合模型"""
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
    
    def evaluate_single_image(self, original_path, hazy_path, depth_path=None):
        """评估单张图像"""
        # 读取图像
        original = cv2.imread(original_path)
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        hazy = cv2.imread(hazy_path)
        hazy = cv2.cvtColor(hazy, cv2.COLOR_BGR2RGB)
        
        # 生成深度图
        if depth_path is None:
            depth_map = self._generate_simple_depth(hazy.shape[:2])
        else:
            depth_map = np.load(depth_path)
        
        # 预处理
        original_tensor, hazy_tensor, depth_tensor = self._preprocess_images(
            original, hazy, depth_map
        )
        
        # 记录推理时间
        start_time = time.time()
        
        # 模型推理
        with torch.no_grad():
            sr_img, depth_pred, sr_mask = self.joint_model(hazy_tensor, depth_tensor)
        
        inference_time = time.time() - start_time
        
        # 后处理
        sr_img = self._postprocess_image(sr_img)
        depth_pred = self._postprocess_depth(depth_pred)
        
        # 计算各项指标
        dehaze_metrics = self._calculate_dehaze_metrics(original, hazy, sr_img)
        sr_metrics = self._calculate_sr_metrics(original, sr_img)
        detection_metrics = self._calculate_detection_metrics(original, hazy, sr_img)
        efficiency_metrics = {
            'inference_time': inference_time,
            'memory_usage': self._get_memory_usage()
        }
        
        return {
            'sr_image': sr_img,
            'depth_pred': depth_pred,
            'dehaze_metrics': dehaze_metrics,
            'sr_metrics': sr_metrics,
            'detection_metrics': detection_metrics,
            'efficiency_metrics': efficiency_metrics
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
    
    def _postprocess_depth(self, tensor):
        """后处理深度tensor"""
        depth = tensor.squeeze(0).cpu().numpy()
        depth = np.clip(depth, 0, 1)
        return depth
    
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
    
    def _calculate_dehaze_metrics(self, original, hazy, dehazed):
        """计算去雾性能指标"""
        # 1. 对比度增强指标
        contrast_original = np.std(cv2.cvtColor(original, cv2.COLOR_RGB2GRAY))
        contrast_hazy = np.std(cv2.cvtColor(hazy, cv2.COLOR_RGB2GRAY))
        contrast_dehazed = np.std(cv2.cvtColor(dehazed, cv2.COLOR_RGB2GRAY))
        
        contrast_improvement = (contrast_dehazed - contrast_hazy) / contrast_hazy if contrast_hazy > 0 else 0
        
        # 2. 亮度恢复指标
        brightness_original = np.mean(original)
        brightness_hazy = np.mean(hazy)
        brightness_dehazed = np.mean(dehazed)
        
        brightness_improvement = (brightness_dehazed - brightness_hazy) / brightness_hazy if brightness_hazy > 0 else 0
        
        # 3. 清晰度提升指标 (Laplacian方差)
        def calculate_sharpness(img):
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            return np.var(laplacian)
        
        sharpness_original = calculate_sharpness(original)
        sharpness_hazy = calculate_sharpness(hazy)
        sharpness_dehazed = calculate_sharpness(dehazed)
        
        sharpness_improvement = (sharpness_dehazed - sharpness_hazy) / sharpness_hazy if sharpness_hazy > 0 else 0
        
        # 4. 色彩恢复指标
        def calculate_color_restoration(original, hazy, dehazed):
            # 计算色彩饱和度
            def get_saturation(img):
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
                return np.mean(hsv[:, :, 1])
            
            sat_original = get_saturation(original)
            sat_hazy = get_saturation(hazy)
            sat_dehazed = get_saturation(dehazed)
            
            color_improvement = (sat_dehazed - sat_hazy) / sat_hazy if sat_hazy > 0 else 0
            return color_improvement
        
        color_improvement = calculate_color_restoration(original, hazy, dehazed)
        
        return {
            'contrast_improvement': contrast_improvement,
            'brightness_improvement': brightness_improvement,
            'sharpness_improvement': sharpness_improvement,
            'color_improvement': color_improvement,
            'contrast_original': contrast_original,
            'contrast_hazy': contrast_hazy,
            'contrast_dehazed': contrast_dehazed,
            'sharpness_original': sharpness_original,
            'sharpness_hazy': sharpness_hazy,
            'sharpness_dehazed': sharpness_dehazed
        }
    
    def _calculate_sr_metrics(self, original, sr_image):
        """计算超分性能指标"""
        # 确保尺寸一致
        if original.shape != sr_image.shape:
            sr_image = cv2.resize(sr_image, (original.shape[1], original.shape[0]))
        
        # 1. 基础图像质量指标
        original_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
        sr_gray = cv2.cvtColor(sr_image, cv2.COLOR_RGB2GRAY)
        
        ssim_score = ssim(original_gray, sr_gray)
        psnr_score = psnr(original, sr_image)
        mse = np.mean((original.astype(np.float32) - sr_image.astype(np.float32)) ** 2)
        
        # 2. 边缘保持指标
        def edge_preservation(original, sr):
            # 使用Sobel算子检测边缘
            gray_orig = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            gray_sr = cv2.cvtColor(sr, cv2.COLOR_RGB2GRAY)
            
            edge_orig = cv2.Sobel(gray_orig, cv2.CV_64F, 1, 1)
            edge_sr = cv2.Sobel(gray_sr, cv2.CV_64F, 1, 1)
            
            # 计算相关系数
            correlation = np.corrcoef(edge_orig.flatten(), edge_sr.flatten())[0, 1]
            return correlation if not np.isnan(correlation) else 0
        
        edge_preservation_score = edge_preservation(original, sr_image)
        
        # 3. 纹理保持指标
        def texture_preservation(original, sr):
            gray_orig = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            gray_sr = cv2.cvtColor(sr, cv2.COLOR_RGB2GRAY)
            
            # 使用局部二值模式(LBP)评估纹理
            lbp_orig = local_binary_pattern(gray_orig, 8, 1, method='uniform')
            lbp_sr = local_binary_pattern(gray_sr, 8, 1, method='uniform')
            
            correlation = np.corrcoef(lbp_orig.flatten(), lbp_sr.flatten())[0, 1]
            return correlation if not np.isnan(correlation) else 0
        
        texture_preservation_score = texture_preservation(original, sr_image)
        
        # 4. 细节增强指标
        def detail_enhancement(original, sr):
            # 计算高频成分
            def get_high_frequency(img):
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                # 使用高斯滤波获取低频成分
                low_freq = cv2.GaussianBlur(gray, (15, 15), 3)
                # 高频成分 = 原图 - 低频成分
                high_freq = gray.astype(np.float32) - low_freq.astype(np.float32)
                return np.std(high_freq)
            
            hf_original = get_high_frequency(original)
            hf_sr = get_high_frequency(sr_image)
            
            detail_enhancement = (hf_sr - hf_original) / hf_original if hf_original > 0 else 0
            return detail_enhancement
        
        detail_enhancement_score = detail_enhancement(original, sr_image)
        
        return {
            'ssim': ssim_score,
            'psnr': psnr_score,
            'mse': mse,
            'edge_preservation': edge_preservation_score,
            'texture_preservation': texture_preservation_score,
            'detail_enhancement': detail_enhancement_score
        }
    
    def _calculate_detection_metrics(self, original, hazy, sr_image):
        """计算目标检测性能指标"""
        detection_results = {
            'original': self._detect_on_image(original),
            'hazy': self._detect_on_image(hazy),
            'sr': self._detect_on_image(sr_image)
        }
        
        # 计算检测质量指标
        def calculate_detection_quality(detection_result):
            if not detection_result['boxes']:
                return {
                    'avg_confidence': 0,
                    'detection_diversity': 0,
                    'spatial_distribution': 0
                }
            
            confidences = [box['confidence'] for box in detection_result['boxes']]
            classes = [box['class'] for box in detection_result['boxes']]
            
            # 平均置信度
            avg_confidence = np.mean(confidences)
            
            # 检测多样性 (不同类别数量)
            detection_diversity = len(set(classes))
            
            # 空间分布 (检测框的分布均匀性)
            def spatial_distribution(boxes):
                if len(boxes) < 2:
                    return 1.0
                
                centers = []
                for box in boxes:
                    x1, y1, x2, y2 = box['box']
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    centers.append([center_x, center_y])
                
                centers = np.array(centers)
                # 计算检测框之间的平均距离
                distances = []
                for i in range(len(centers)):
                    for j in range(i+1, len(centers)):
                        dist = np.linalg.norm(centers[i] - centers[j])
                        distances.append(dist)
                
                return np.mean(distances) if distances else 0
            
            spatial_dist = spatial_distribution(detection_result['boxes'])
            
            return {
                'avg_confidence': avg_confidence,
                'detection_diversity': detection_diversity,
                'spatial_distribution': spatial_dist
            }
        
        quality_metrics = {}
        for key, result in detection_results.items():
            quality_metrics[key] = calculate_detection_quality(result)
        
        return {
            'detection_results': detection_results,
            'quality_metrics': quality_metrics
        }
    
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
    
    def _get_memory_usage(self):
        """获取内存使用情况"""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024**2  # MB
        else:
            return 0
    
    def evaluate_dataset(self, test_data_dir, output_dir):
        """评估整个数据集"""
        test_data_dir = Path(test_data_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取测试图像
        images_dir = test_data_dir / 'images'
        
        if not images_dir.exists():
            print(f"错误: 找不到图像目录 {images_dir}")
            return
        
        # 获取所有雾气图像
        haze_images = list(images_dir.glob('*_haze*.jpg')) + list(images_dir.glob('*_haze*.png'))
        
        print(f"开始评估，共 {len(haze_images)} 张图像")
        
        # 按雾气强度分组
        haze_level_results = defaultdict(list)
        all_results = []
        
        for hazy_img_path in tqdm(haze_images, desc="评估图像"):
            # 获取对应的原图路径
            img_name = hazy_img_path.stem.split('_')[0]
            original_path = images_dir / f"{img_name}.jpg"
            
            if not original_path.exists():
                continue
            
            # 评估单张图像
            result = self.evaluate_single_image(str(original_path), str(hazy_img_path))
            
            # 按雾气强度分组
            haze_level = self._estimate_haze_level(hazy_img_path)
            haze_level_results[haze_level].append(result)
            all_results.append(result)
            
            # 保存可视化结果
            self._save_visualization(result, output_dir, img_name, haze_level)
        
        # 分析结果
        self._analyze_results(haze_level_results, all_results)
        
        # 保存评估报告
        self._save_evaluation_report(output_dir)
        
        print(f"评估完成！结果保存在: {output_dir}")
    
    def _estimate_haze_level(self, hazy_path):
        """估算雾气强度"""
        filename = Path(hazy_path).stem
        if 'light_haze' in filename:
            return 'light'
        elif 'medium_haze' in filename:
            return 'medium'
        elif 'heavy_haze' in filename:
            return 'heavy'
        else:
            return 'unknown'
    
    def _save_visualization(self, result, output_dir, img_name, haze_level):
        """保存可视化结果"""
        haze_dir = output_dir / haze_level
        haze_dir.mkdir(exist_ok=True)
        
        # 保存超分图像
        sr_img = result['sr_image']
        sr_path = haze_dir / f"{img_name}_sr.jpg"
        cv2.imwrite(str(sr_path), cv2.cvtColor(sr_img, cv2.COLOR_RGB2BGR))
        
        # 保存评估结果信息
        info_path = haze_dir / f"{img_name}_evaluation.json"
        with open(info_path, 'w') as f:
            json.dump(result, f, indent=2, default=str)
    
    def _analyze_results(self, haze_level_results, all_results):
        """分析评估结果"""
        # 按雾气强度分析
        for haze_level, results in haze_level_results.items():
            self._analyze_haze_level(haze_level, results)
        
        # 整体分析
        self._analyze_overall_performance(all_results)
        
        # 计算综合评分
        self._calculate_comprehensive_score()
    
    def _analyze_haze_level(self, haze_level, results):
        """分析特定雾气强度的性能"""
        # 去雾指标
        dehaze_metrics = [r['dehaze_metrics'] for r in results]
        
        avg_contrast_improvement = np.mean([m['contrast_improvement'] for m in dehaze_metrics])
        avg_brightness_improvement = np.mean([m['brightness_improvement'] for m in dehaze_metrics])
        avg_sharpness_improvement = np.mean([m['sharpness_improvement'] for m in dehaze_metrics])
        avg_color_improvement = np.mean([m['color_improvement'] for m in dehaze_metrics])
        
        # 超分指标
        sr_metrics = [r['sr_metrics'] for r in results]
        
        avg_ssim = np.mean([m['ssim'] for m in sr_metrics])
        avg_psnr = np.mean([m['psnr'] for m in sr_metrics])
        avg_edge_preservation = np.mean([m['edge_preservation'] for m in sr_metrics])
        avg_texture_preservation = np.mean([m['texture_preservation'] for m in sr_metrics])
        
        # 检测指标
        detection_metrics = [r['detection_metrics'] for r in results]
        
        # 计算检测率
        original_detections = [m['detection_results']['original']['detected'] for m in detection_metrics]
        hazy_detections = [m['detection_results']['hazy']['detected'] for m in detection_metrics]
        sr_detections = [m['detection_results']['sr']['detected'] for m in detection_metrics]
        
        original_rate = sum(original_detections) / len(original_detections) if original_detections else 0
        hazy_rate = sum(hazy_detections) / len(hazy_detections) if hazy_detections else 0
        sr_rate = sum(sr_detections) / len(sr_detections) if sr_detections else 0
        
        # 效率指标
        efficiency_metrics = [r['efficiency_metrics'] for r in results]
        avg_inference_time = np.mean([m['inference_time'] for m in efficiency_metrics])
        avg_memory_usage = np.mean([m['memory_usage'] for m in efficiency_metrics])
        
        self.results['haze_level_analysis'][haze_level] = {
            'dehaze_metrics': {
                'avg_contrast_improvement': avg_contrast_improvement,
                'avg_brightness_improvement': avg_brightness_improvement,
                'avg_sharpness_improvement': avg_sharpness_improvement,
                'avg_color_improvement': avg_color_improvement
            },
            'sr_metrics': {
                'avg_ssim': avg_ssim,
                'avg_psnr': avg_psnr,
                'avg_edge_preservation': avg_edge_preservation,
                'avg_texture_preservation': avg_texture_preservation
            },
            'detection_metrics': {
                'original_rate': original_rate,
                'hazy_rate': hazy_rate,
                'sr_rate': sr_rate,
                'improvement': sr_rate - hazy_rate
            },
            'efficiency_metrics': {
                'avg_inference_time': avg_inference_time,
                'avg_memory_usage': avg_memory_usage
            }
        }
    
    def _analyze_overall_performance(self, all_results):
        """分析整体性能"""
        # 计算整体统计
        total_images = len(all_results)
        
        # 去雾指标
        dehaze_metrics = [r['dehaze_metrics'] for r in all_results]
        sr_metrics = [r['sr_metrics'] for r in all_results]
        efficiency_metrics = [r['efficiency_metrics'] for r in all_results]
        
        self.results['overall_metrics'] = {
            'total_images': total_images,
            'avg_contrast_improvement': np.mean([m['contrast_improvement'] for m in dehaze_metrics]),
            'avg_sharpness_improvement': np.mean([m['sharpness_improvement'] for m in dehaze_metrics]),
            'avg_ssim': np.mean([m['ssim'] for m in sr_metrics]),
            'avg_psnr': np.mean([m['psnr'] for m in sr_metrics]),
            'avg_inference_time': np.mean([m['inference_time'] for m in efficiency_metrics]),
            'avg_memory_usage': np.mean([m['memory_usage'] for m in efficiency_metrics])
        }
    
    def _calculate_comprehensive_score(self):
        """计算综合评分"""
        overall = self.results['overall_metrics']
        
        # 去雾得分 (0-100)
        dehaze_score = (
            min(100, max(0, overall['avg_contrast_improvement'] * 100)) +
            min(100, max(0, overall['avg_sharpness_improvement'] * 100)) +
            min(100, max(0, (1 - abs(overall['avg_brightness_improvement'])) * 100))
        ) / 3
        
        # 超分得分 (0-100)
        sr_score = (
            overall['avg_ssim'] * 40 +
            min(100, overall['avg_psnr'] * 2) +
            max(0, 100 - overall['avg_mse'] * 1000)
        ) / 3
        
        # 效率得分 (0-100)
        efficiency_score = max(0, 100 - overall['avg_inference_time'] * 100)
        
        # 综合得分
        comprehensive_score = (
            0.4 * sr_score +
            0.4 * dehaze_score +
            0.2 * efficiency_score
        )
        
        self.results['comprehensive_metrics'] = {
            'dehaze_score': dehaze_score,
            'sr_score': sr_score,
            'efficiency_score': efficiency_score,
            'comprehensive_score': comprehensive_score,
            'grade': self._get_grade(comprehensive_score)
        }
    
    def _get_grade(self, score):
        """根据得分给出等级"""
        if score >= 90:
            return 'A+'
        elif score >= 80:
            return 'A'
        elif score >= 70:
            return 'B'
        elif score >= 60:
            return 'C'
        else:
            return 'D'
    
    def _save_evaluation_report(self, output_dir):
        """保存评估报告"""
        report_path = output_dir / 'enhanced_evaluation_report.json'
        
        with open(report_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # 打印结果摘要
        self._print_evaluation_summary()
    
    def _print_evaluation_summary(self):
        """打印评估结果摘要"""
        print("\n" + "="*60)
        print("增强版模型评估结果摘要")
        print("="*60)
        
        overall = self.results['overall_metrics']
        comprehensive = self.results['comprehensive_metrics']
        
        print(f"\n📊 整体性能指标:")
        print(f"  总图像数: {overall['total_images']}")
        print(f"  平均推理时间: {overall['avg_inference_time']:.3f}秒")
        print(f"  平均内存使用: {overall['avg_memory_usage']:.2f}MB")
        
        print(f"\n🎯 去雾性能:")
        print(f"  对比度提升: {overall['avg_contrast_improvement']:.2%}")
        print(f"  清晰度提升: {overall['avg_sharpness_improvement']:.2%}")
        
        print(f"\n🔍 超分性能:")
        print(f"  平均SSIM: {overall['avg_ssim']:.4f}")
        print(f"  平均PSNR: {overall['avg_psnr']:.2f}dB")
        
        print(f"\n📈 综合评分:")
        print(f"  去雾得分: {comprehensive['dehaze_score']:.1f}/100")
        print(f"  超分得分: {comprehensive['sr_score']:.1f}/100")
        print(f"  效率得分: {comprehensive['efficiency_score']:.1f}/100")
        print(f"  综合得分: {comprehensive['comprehensive_score']:.1f}/100")
        print(f"  等级: {comprehensive['grade']}")
        
        print(f"\n🌫️ 按雾气强度分析:")
        for haze_level, analysis in self.results['haze_level_analysis'].items():
            print(f"\n  {haze_level} 雾气:")
            print(f"    对比度提升: {analysis['dehaze_metrics']['avg_contrast_improvement']:.2%}")
            print(f"    清晰度提升: {analysis['dehaze_metrics']['avg_sharpness_improvement']:.2%}")
            print(f"    SSIM: {analysis['sr_metrics']['avg_ssim']:.4f}")
            print(f"    PSNR: {analysis['sr_metrics']['avg_psnr']:.2f}dB")
            print(f"    检测率提升: {analysis['detection_metrics']['improvement']:.2%}")


def main():
    parser = argparse.ArgumentParser(description='增强版模型评估器')
    parser.add_argument('--model_path', type=str, required=True,
                       help='训练好的模型路径')
    parser.add_argument('--test_data_dir', type=str, required=True,
                       help='测试数据集目录')
    parser.add_argument('--output_dir', type=str, default='./enhanced_evaluation_results',
                       help='评估结果输出目录')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备类型 (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 创建评估器
    evaluator = EnhancedModelEvaluator(args.model_path, args.device)
    
    # 开始评估
    evaluator.evaluate_dataset(args.test_data_dir, args.output_dir)


if __name__ == '__main__':
    main() 