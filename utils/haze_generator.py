import os
import cv2
import numpy as np
from PIL import Image
import argparse
from tqdm import tqdm
import random
import json
from pathlib import Path


class HazeGenerator:
    """雾气生成器 - 基于大气散射模型"""
    
    def __init__(self):
        self.device = 'cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'
    
    def generate_haze(self, img, A=0.3, beta=0.2):
        """
        基于大气散射模型生成雾气图像
        
        Args:
            img: 输入图像 (H, W, C)
            A: 大气光强度 [0, 1]
            beta: 散射系数 [0, 3]
            
        Returns:
            haze_img: 带雾气的图像
        """
        # 转换为float类型
        img = img.astype(np.float32) / 255.0
        
        # 生成简单的深度图（基于图像位置）
        h, w = img.shape[:2]
        depth_map = self._generate_simple_depth(h, w)
        
        # 确保深度图在[0, 1]范围内
        depth_map = np.clip(depth_map, 0, 1)
        
        # 计算透射率
        transmission = np.exp(-beta * depth_map)
        
        # 扩展transmission到3通道以匹配图像
        transmission = np.expand_dims(transmission, axis=2)
        transmission = np.repeat(transmission, 3, axis=2)
        
        # 生成雾气图像
        haze_img = img * transmission + A * (1 - transmission)
        
        # 转换回uint8
        haze_img = np.clip(haze_img * 255, 0, 255).astype(np.uint8)
        
        return haze_img
    
    def _generate_simple_depth(self, height, width):
        """生成简单的深度图（基于图像位置）"""
        # 创建基于位置的深度图：中心较近，边缘较远
        y, x = np.ogrid[:height, :width]
        center_y, center_x = height / 2, width / 2
        
        # 计算到中心的距离
        distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        
        # 归一化距离到[0, 1]
        max_distance = np.sqrt(center_x**2 + center_y**2)
        depth = distance / max_distance
        
        # 应用高斯模糊使深度变化更平滑
        depth = cv2.GaussianBlur(depth, (15, 15), 3)
        
        return depth


class VisDroneHazeProcessor:
    """VisDrone数据集雾气处理器"""
    
    def __init__(self, visdrone_root, output_root):
        self.visdrone_root = Path(visdrone_root)
        self.output_root = Path(output_root)
        self.haze_generator = HazeGenerator()
        
        # 创建输出目录
        self.output_root.mkdir(parents=True, exist_ok=True)
        (self.output_root / 'images').mkdir(exist_ok=True)
        (self.output_root / 'annotations').mkdir(exist_ok=True)
        
        # 只使用三种雾气配置
        self.haze_configs = [
            {'A': 0.3, 'beta': 0.2, 'name': 'light_haze'},
            {'A': 0.3, 'beta': 0.5, 'name': 'medium_haze'},
            {'A': 0.3, 'beta': 1.0, 'name': 'heavy_haze'},
        ]
    
    def process_dataset(self, split='train'):
        """处理VisDrone数据集的指定分割"""
        # 直接使用visdrone_root作为分割目录
        split_dir = self.visdrone_root
        if not split_dir.exists():
            print(f"错误: 找不到分割目录 {split_dir}")
            return
        
        # 获取图像和标注文件
        images_dir = split_dir / 'images'
        annotations_dir = split_dir / 'annotations'
        
        if not images_dir.exists():
            print(f"错误: 找不到图像目录 {images_dir}")
            return
        
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        
        print(f"开始处理数据集，共 {len(image_files)} 张图像")
        print(f"将为每张图像生成 {len(self.haze_configs)} 种雾气强度")
        
        for img_file in tqdm(image_files, desc=f"处理图像"):
            self._process_single_image(img_file, annotations_dir)
    
    def _process_single_image(self, img_file, annotations_dir):
        """处理单张图像"""
        # 读取图像
        img = cv2.imread(str(img_file))
        if img is None:
            print(f"警告: 无法读取图像 {img_file}")
            return
        
        # 查找对应的标注文件
        annotation_file = annotations_dir / f"{img_file.stem}.txt"
        
        # 为每种雾气配置生成图像
        for config in self.haze_configs:
            # 生成雾气图像
            haze_img = self.haze_generator.generate_haze(
                img, A=config['A'], beta=config['beta']
            )
            
            # 保存雾气图像
            output_img_name = f"{img_file.stem}_{config['name']}.jpg"
            output_img_path = self.output_root / 'images' / output_img_name
            cv2.imwrite(str(output_img_path), haze_img)
            
            # 复制标注文件（如果存在）
            if annotation_file.exists():
                output_anno_name = f"{img_file.stem}_{config['name']}.txt"
                output_anno_path = self.output_root / 'annotations' / output_anno_name
                
                # 复制标注文件
                import shutil
                shutil.copy2(str(annotation_file), str(output_anno_path))
    
    def create_dataset_info(self):
        """创建数据集信息文件"""
        info = {
            'dataset_name': 'VisDrone_Haze',
            'description': 'VisDrone数据集添加人工雾气后的版本',
            'haze_configs': self.haze_configs,
            'original_dataset': str(self.visdrone_root),
            'generated_at': str(Path.cwd()),
            'total_images': len(list((self.output_root / 'images').glob('*.jpg'))),
            'total_annotations': len(list((self.output_root / 'annotations').glob('*.txt'))),
            'note': '使用简单深度图生成雾气，预训练模型将负责深度预测'
        }
        
        with open(self.output_root / 'dataset_info.json', 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"数据集信息已保存到 {self.output_root / 'dataset_info.json'}")


def main():
    parser = argparse.ArgumentParser(description='为VisDrone数据集添加人工雾气')
    parser.add_argument('--visdrone_root', type=str, required=True,
                       help='VisDrone数据集根目录路径')
    parser.add_argument('--output_root', type=str, required=True,
                       help='输出目录路径')
    parser.add_argument('--split', type=str, default='train',
                       choices=['train', 'val', 'test'],
                       help='要处理的数据分割')
    
    args = parser.parse_args()
    
    # 创建处理器
    processor = VisDroneHazeProcessor(args.visdrone_root, args.output_root)
    
    # 处理数据集
    processor.process_dataset(args.split)
    
    # 创建数据集信息
    processor.create_dataset_info()
    
    print(f"雾气生成完成！输出目录: {args.output_root}")
    print("注意：生成的雾气图像使用简单深度图，预训练模型将负责深度预测")


if __name__ == '__main__':
    main() 