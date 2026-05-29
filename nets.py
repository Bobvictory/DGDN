import torch
import torch.nn as nn
import torch.nn.functional as F
from modules import DepthGuidedCBAM

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.MaxPool2d(2)
        self.cbam = DepthGuidedCBAM(out_channels)
    def forward(self, x, depth):
        x = self.conv(x)
        d = F.interpolate(depth, size=x.shape[2:], mode='bilinear', align_corners=False)
        x = self.cbam(x, d)
        x_pooled = self.pool(x)
        return x, x_pooled

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        # 输入通道数 = out_channels (上采样后) + skip_channels (skip connection)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.cbam = DepthGuidedCBAM(out_channels)
    def forward(self, x, skip, depth):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        d = F.interpolate(depth, size=x.shape[2:], mode='bilinear', align_corners=False)
        x = self.conv(x)
        x = self.cbam(x, d)
        return x

class DehazeNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=32):
        super().__init__()
        self.enc1 = EncoderBlock(in_channels, base_channels)
        self.enc2 = EncoderBlock(base_channels, base_channels*2)
        self.enc3 = EncoderBlock(base_channels*2, base_channels*4)
        self.enc4 = EncoderBlock(base_channels*4, base_channels*8)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels*8, base_channels*8, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.dec4 = DecoderBlock(base_channels*8, base_channels*4, base_channels*8)
        self.dec3 = DecoderBlock(base_channels*4, base_channels*2, base_channels*4)
        self.dec2 = DecoderBlock(base_channels*2, base_channels, base_channels*2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_channels+base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 3, 1)
        )
        # 新增深度预测分支
        self.depth_head = nn.Sequential(
            nn.Conv2d(base_channels+base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 1, 1),
            nn.Sigmoid()
        )
    def forward(self, x, depth):
        s1, x1 = self.enc1(x, depth)
        s2, x2 = self.enc2(x1, depth)
        s3, x3 = self.enc3(x2, depth)
        s4, x4 = self.enc4(x3, depth)
        b = self.bottleneck(x4)
        d4 = self.dec4(b, s4, depth)
        d3 = self.dec3(d4, s3, depth)
        d2 = self.dec2(d3, s2, depth)
        # 调整s1的尺寸以匹配d2
        s1_resized = F.interpolate(s1, size=d2.shape[2:], mode='bilinear', align_corners=False)
        feat = torch.cat([d2, s1_resized], dim=1)
        d1 = self.dec1(feat)
        depth_pred = self.depth_head(feat)
        return d1, depth_pred

class SimpleSRNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 3, padding=1)
        )
    def forward(self, x):
        return self.body(x)

class DepthAwareSelectiveSR(nn.Module):
    def __init__(self, sr_net, threshold=0.6):
        super().__init__()
        self.sr_net = sr_net
        self.threshold = threshold
    def forward(self, dehaze_img, depth_map):
        mask = (depth_map > self.threshold).float()
        x = torch.cat([dehaze_img, depth_map], dim=1)
        sr_img = self.sr_net(x)
        out = sr_img * mask + dehaze_img * (1 - mask)
        return out, mask

class JointDehazeWithSR(nn.Module):
    """联合去雾超分网络 - 集成YOLO检测反馈"""
    def __init__(self):
        super().__init__()
        self.dehaze_net = DehazeNet()
        self.sr_net = DepthAwareSelectiveSR(SimpleSRNet())
        # 加载YOLO模型用于在线检测
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO('visDrone.pt')
            # 设置YOLO模型为评估模式，避免与训练模式冲突
            self.yolo_model.eval()
            self.yolo_available = True
            print("YOLO模型加载成功")
        except Exception as e:
            self.yolo_available = False
            print(f"警告: YOLO模型不可用，将使用默认权重。错误: {e}")
        
    def forward(self, haze_img, depth_img):
        dehaze_img, depth_pred = self.dehaze_net(haze_img, depth_img)
        sr_img, sr_mask = self.sr_net(dehaze_img, depth_pred)
        
        # 恢复到原始输入尺寸
        target_size = haze_img.shape[2:]
        sr_img = F.interpolate(sr_img, size=target_size, mode='bilinear', align_corners=False)
        depth_pred = F.interpolate(depth_pred, size=target_size, mode='bilinear', align_corners=False)
        sr_mask = F.interpolate(sr_mask, size=target_size, mode='bilinear', align_corners=False)
        
        return sr_img, depth_pred, sr_mask
    
    def set_train_mode(self, mode=True):
        """设置训练模式，避免与YOLO的train方法冲突"""
        self.dehaze_net.train(mode)
        self.sr_net.train(mode)
        return self
    
    def detect_vehicles(self, sr_img):
        """使用YOLO检测车辆 - 支持多车辆检测和位置分析"""
        if not self.yolo_available:
            return False, 0, []
        
        try:
            # 修复PIL图像转换问题
            import torchvision.transforms as transforms
            from PIL import Image
            import numpy as np
            
            # 确保sr_img是正确的格式
            if sr_img.dim() == 4:
                sr_img = sr_img.squeeze(0)  # 移除batch维度
            
            # 转换为numpy数组并确保数值范围正确
            sr_img_np = sr_img.detach().cpu().numpy()
            
            # 确保数值范围在[0, 1]之间
            if sr_img_np.max() > 1.0:
                sr_img_np = sr_img_np / 255.0
            elif sr_img_np.max() <= 1.0:
                # 如果已经在[0,1]范围内，确保最小值不小于0
                sr_img_np = np.clip(sr_img_np, 0, 1)
            
            # 转换为uint8格式
            sr_img_uint8 = (sr_img_np * 255).astype(np.uint8)
            
            # 确保通道顺序正确 (C, H, W) -> (H, W, C)
            if sr_img_uint8.shape[0] == 3:  # 如果通道在第一维
                sr_img_uint8 = np.transpose(sr_img_uint8, (1, 2, 0))
            
            # 转换为PIL图像
            pil_img = Image.fromarray(sr_img_uint8)
            
            # YOLO检测 - 降低置信度阈值以检测小目标
            results = self.yolo_model(pil_img, conf=0.05)  # 从0.15降低到0.05
            
            # 检查是否检测到车辆 (类别3,4,5,8: car, van, truck, bus)
            car_classes = [3, 4, 5, 8]
            vehicle_count = 0
            vehicle_boxes = []
            
            for r in results:
                if len(r.boxes) > 0:
                    clss = r.boxes.cls.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    boxes = r.boxes.xyxy.cpu().numpy()
                    
                    for i, cls_id in enumerate(clss):
                        if int(cls_id) in car_classes:
                            vehicle_count += 1
                            # 计算车辆位置信息
                            box = boxes[i]
                            center_x = (box[0] + box[2]) / 2
                            center_y = (box[1] + box[3]) / 2
                            area = (box[2] - box[0]) * (box[3] - box[1])
                            
                            vehicle_boxes.append({
                                'box': boxes[i],
                                'class': int(cls_id),
                                'confidence': confs[i],
                                'center': (center_x, center_y),
                                'area': area
                            })
            
            return vehicle_count > 0, vehicle_count, vehicle_boxes
        except Exception as e:
            print(f"YOLO检测异常: {e}")
            return False, 0, []

class DehazeWithSelectiveSR(nn.Module):
    def __init__(self):
        super().__init__()
        self.dehaze_net = DehazeNet()
        self.sr_net = DepthAwareSelectiveSR(SimpleSRNet())
    def forward(self, haze_img, depth_img):
        dehaze_img, depth_pred = self.dehaze_net(haze_img, depth_img)
        sr_img = self.sr_net(dehaze_img, depth_pred)
        return sr_img, depth_pred
