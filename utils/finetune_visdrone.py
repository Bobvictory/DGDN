import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json
import cv2
from PIL import Image

# 导入现有的模块
from dataset_loader import ImageFolder
from dataset_transform import Compose, Resize, RandomHorizontallyFlip, ToTensor
from loss import CharbonnierLoss, Laplacian_Loss, VGG_loss
from nets import JointDehazeWithSR


class VisDroneDataset:
    """VisDrone数据集加载器"""
    def __init__(self, root, transform=None, is_train=True):
        self.root = Path(root)
        self.transform = transform
        self.is_train = is_train
        
        # 获取图像和标注文件
        self.images_dir = self.root / 'images'
        self.annotations_dir = self.root / 'annotations'
        
        # 获取所有图像文件
        self.image_files = list(self.images_dir.glob('*.jpg')) + list(self.images_dir.glob('*.png'))
        
        print(f"加载VisDrone数据集: {len(self.image_files)} 张图像")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, index):
        img_file = self.image_files[index]
        
        # 读取图像
        img = cv2.imread(str(img_file))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        
        # 读取标注文件（如果存在）
        annotation_file = self.annotations_dir / f"{img_file.stem}.txt"
        targets = self._load_annotations(annotation_file) if annotation_file.exists() else []
        
        # 生成深度图（基于标注信息）
        depth_map = self._generate_depth_from_annotations(img.size, targets)
        
        # 应用变换
        if self.transform:
            img, depth_map = self.transform(img, depth_map)
        
        return img, img, depth_map  # 返回 (original, haze, depth) 格式
    
    def _load_annotations(self, annotation_file):
        """加载标注文件"""
        targets = []
        try:
            with open(annotation_file, 'r') as f:
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) >= 6:
                        # VisDrone格式: <frame_index>,<target_id>,<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
                        x, y, w, h = map(float, parts[2:6])
                        category = int(parts[7]) if len(parts) > 7 else 0
                        targets.append({
                            'bbox': [x, y, w, h],
                            'category': category
                        })
        except Exception as e:
            print(f"警告: 无法读取标注文件 {annotation_file}: {e}")
        
        return targets
    
    def _generate_depth_from_annotations(self, img_size, targets):
        """从标注信息生成深度图"""
        width, height = img_size
        depth_map = np.zeros((height, width), dtype=np.float32)
        
        for target in targets:
            x, y, w, h = target['bbox']
            # 根据目标大小估算深度
            area = w * h
            # 面积越大，深度越小（越近）
            depth = max(0.1, 1.0 - area / (width * height))
            
            # 在目标区域设置深度值
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
            
            # 确保坐标在图像范围内
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            
            if x2 > x1 and y2 > y1:
                depth_map[y1:y2, x1:x2] = depth
        
        # 平滑深度图
        depth_map = cv2.GaussianBlur(depth_map, (21, 21), 5)
        
        return depth_map


class VisDroneTransform:
    """VisDrone数据集变换"""
    def __init__(self, img_size):
        self.img_size = img_size
    
    def __call__(self, img, depth_map):
        # 调整图像大小
        img = img.resize(self.img_size, Image.BILINEAR)
        
        # 调整深度图大小
        depth_map = cv2.resize(depth_map, self.img_size)
        
        # 转换为tensor
        img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        depth_map = torch.from_numpy(depth_map).unsqueeze(0).float()
        
        return img, depth_map


class FreezeDehazeTrainer:
    """冻结去雾模块的训练器"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载预训练模型
        self.net = self._load_pretrained_model()
        
        # 冻结去雾模块
        self._freeze_dehaze_modules()
        
        # 损失函数
        self.sr_loss = CharbonnierLoss()
        self.lapl_loss = Laplacian_Loss()
        self.vgg_loss = VGG_loss()
        
        # 优化器（只优化未冻结的参数）
        trainable_params = filter(lambda p: p.requires_grad, self.net.parameters())
        self.optimizer = optim.Adam(trainable_params, lr=config.lr, weight_decay=config.weight_decay)
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=config.lr_step, gamma=config.lr_gamma)
    
    def _load_pretrained_model(self):
        """加载预训练模型"""
        net = JointDehazeWithSR().to(self.device)
        
        if os.path.exists(self.config.pretrained_path):
            print(f"加载预训练模型: {self.config.pretrained_path}")
            checkpoint = torch.load(self.config.pretrained_path, map_location=self.device)
            net.load_state_dict(checkpoint, strict=False)
        else:
            print(f"警告: 预训练模型不存在 {self.config.pretrained_path}")
        
        return net
    
    def _freeze_dehaze_modules(self):
        """冻结去雾模块的参数"""
        print("冻结去雾模块参数...")
        
        # 冻结DehazeNet的参数
        for name, param in self.net.dehaze_net.named_parameters():
            param.requires_grad = False
            print(f"冻结: {name}")
        
        # 冻结深度预测分支
        for name, param in self.net.dehaze_net.depth_head.named_parameters():
            param.requires_grad = False
            print(f"冻结: {name}")
        
        # 统计可训练参数
        trainable_params = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.net.parameters())
        
        print(f"可训练参数: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.1f}%)")
    
    def train(self):
        """训练函数"""
        # 数据加载器
        transform = VisDroneTransform(self.config.img_size)
        train_dataset = VisDroneDataset(self.config.visdrone_root, transform=transform, is_train=True)
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, 
                                shuffle=True, num_workers=self.config.num_workers)
        
        # 创建输出目录
        os.makedirs(self.config.checkpoint, exist_ok=True)
        
        # 训练循环
        curr_iter = 0
        for epoch in range(self.config.epochs):
            epoch_loss = 0.0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.epochs}")
            for batch_idx, (original, haze, depth) in enumerate(pbar):
                original = original.to(self.device)
                haze = haze.to(self.device)
                depth = depth.to(self.device)
                
                # 前向传播
                with torch.no_grad():
                    # 使用预训练的去雾模块生成去雾图像
                    dehaze_img, depth_pred = self.net.dehaze_net(haze, depth)
                
                # 超分模块前向传播
                sr_img, sr_mask = self.net.sr_net(dehaze_img, depth_pred)
                
                # 计算损失（只计算超分相关损失）
                loss_sr = self.sr_loss(sr_img, original) + \
                         0.8 * (self.lapl_loss(sr_img, original) + self.vgg_loss(sr_img, original))
                
                # 反向传播
                self.optimizer.zero_grad()
                loss_sr.backward()
                self.optimizer.step()
                
                epoch_loss += loss_sr.item()
                curr_iter += 1
                
                # 更新进度条
                pbar.set_postfix({
                    'loss': f"{loss_sr.item():.6f}",
                    'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
                })
                
                # 保存检查点
                if curr_iter % self.config.save_interval == 0:
                    self._save_checkpoint(curr_iter)
            
            # 更新学习率
            self.scheduler.step()
            
            # 打印epoch统计
            avg_loss = epoch_loss / len(train_loader)
            print(f"Epoch {epoch+1} 完成, 平均损失: {avg_loss:.6f}")
    
    def _save_checkpoint(self, iteration):
        """保存检查点"""
        checkpoint_path = os.path.join(self.config.checkpoint, f'finetune_{iteration}.pth')
        torch.save({
            'iteration': iteration,
            'model_state_dict': self.net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }, checkpoint_path)
        print(f"检查点已保存: {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description='在VisDrone数据集上微调超分和目标识别模块')
    parser.add_argument('--visdrone_root', type=str, required=True,
                       help='VisDrone数据集根目录路径')
    parser.add_argument('--pretrained_path', type=str, required=True,
                       help='预训练模型路径')
    parser.add_argument('--checkpoint', type=str, default='./finetune_checkpoint',
                       help='检查点保存目录')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载器工作进程数')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--lr_step', type=int, default=10,
                       help='学习率衰减步长')
    parser.add_argument('--lr_gamma', type=float, default=0.5,
                       help='学习率衰减因子')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='权重衰减')
    parser.add_argument('--epochs', type=int, default=20,
                       help='训练轮数')
    parser.add_argument('--save_interval', type=int, default=1000,
                       help='保存检查点间隔')
    parser.add_argument('--img_size', type=int, nargs=2, default=[1024, 512],
                       help='图像尺寸 [width, height]')
    
    config = parser.parse_args()
    
    # 创建训练器
    trainer = FreezeDehazeTrainer(config)
    
    # 开始训练
    trainer.train()
    
    print("微调训练完成！")


if __name__ == '__main__':
    main() 