import argparse
import os
import torch
from torch import optim
from torch.backends import cudnn
from torch.utils.data import DataLoader
import dataset_transform
from nets import DehazeWithSelectiveSR, JointDehazeWithSR
from loss import CharbonnierLoss, Laplacian_Loss, VGG_loss
from dataset_loader import ImageFolder
from utils import AvgLoss
from tqdm import tqdm
cudnn.benchmark = True

# # 原有不用的模块（已弃用）
# from nets import Net
# from loss import CharbonnierLoss, Laplacian_Loss, VGG_loss
# from dataset_loader import ImageFolder
# from utils import AvgLoss


class AdaptiveWeightScheduler:
    """自适应权重调度器 - 智能处理小目标检测问题"""
    def __init__(self, initial_sr_weight=1.0, min_weight=0.1, max_weight=2.0):
        self.sr_weight = initial_sr_weight
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.detection_history = []
        self.consecutive_no_detection = 0  # 连续未检测到车辆的次数
        self.max_consecutive_no_detection = 20  # 最大连续未检测次数
        
    def update_weight(self, vehicle_detected, vehicle_count=0, vehicle_boxes=[]):
        """根据车辆检测结果更新权重 - 智能处理小目标问题"""
        self.detection_history.append(vehicle_detected)
        
        # 保持最近20次检测的历史（增加历史长度）
        if len(self.detection_history) > 20:
            self.detection_history.pop(0)
        
        # 计算检测率
        detection_rate = sum(self.detection_history) / len(self.detection_history)
        
        if vehicle_detected:
            # 检测到车辆，重置连续未检测计数
            self.consecutive_no_detection = 0
            
            # 检测到车辆，根据车辆数量和质量调整权重
            if vehicle_count == 1:
                # 单车辆：根据置信度调整
                avg_confidence = vehicle_boxes[0]['confidence'] if vehicle_boxes else 0.5
                if avg_confidence > 0.8:
                    # 高置信度：大幅降低权重
                    self.sr_weight = max(self.sr_weight * 0.90, self.min_weight)
                else:
                    # 低置信度：适度降低权重
                    self.sr_weight = max(self.sr_weight * 0.95, self.min_weight)
            elif vehicle_count > 1:
                # 多车辆：根据平均置信度调整
                avg_confidence = sum(v['confidence'] for v in vehicle_boxes) / len(vehicle_boxes)
                if avg_confidence > 0.7:
                    # 多车辆且高置信度：大幅降低权重
                    self.sr_weight = max(self.sr_weight * 0.85, self.min_weight)
                else:
                    # 多车辆但低置信度：适度降低权重
                    self.sr_weight = max(self.sr_weight * 0.90, self.min_weight)
            else:
                # 默认情况
                self.sr_weight = max(self.sr_weight * 0.95, self.min_weight)
        else:
            # 没检测到车辆
            self.consecutive_no_detection += 1
            
            # 智能权重调整策略
            if self.consecutive_no_detection <= 5:
                # 前5次未检测：正常增加权重
                self.sr_weight = min(self.sr_weight * 1.05, self.max_weight)
            elif self.consecutive_no_detection <= 10:
                # 5-10次未检测：减缓增加速度
                self.sr_weight = min(self.sr_weight * 1.02, self.max_weight)
            elif self.consecutive_no_detection <= 15:
                # 10-15次未检测：进一步减缓
                self.sr_weight = min(self.sr_weight * 1.01, self.max_weight)
            else:
                # 超过15次未检测：停止增加权重，保持稳定
                # 可能是数据集中车辆太小或太少
                pass  # 不增加权重，保持当前值
        
        return self.sr_weight

def train(config):
    data_transform = dataset_transform.Compose([
        dataset_transform.Resize(config.img_size),
        dataset_transform.RandomHorizontallyFlip(),
        dataset_transform.ToTensor()
    ])
    train_set = ImageFolder(config.root, data_transform=data_transform, is_train=True)
    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              num_workers=config.num_workers, shuffle=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 使用联合网络
    net = JointDehazeWithSR().to(device).set_train_mode(True)
    Char_loss = CharbonnierLoss()
    Lapl_loss = Laplacian_Loss()
    Vgg_loss = VGG_loss()
    optimizer = optim.Adam(net.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    # 自适应权重调度器
    weight_scheduler = AdaptiveWeightScheduler(
        initial_sr_weight=config.sr_weight,
        min_weight=0.1,
        max_weight=2.0
    )
    if not os.path.exists(config.checkpoint):
        os.mkdir(config.checkpoint)
    log_path = os.path.join(config.checkpoint, config.log_name)
    curr_iter = 0
    while True:
        train_loss_record = AvgLoss()
        # tqdm进度条
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch iter {curr_iter}")
        for i, data in pbar:
            optimizer.param_groups[0]['lr'] = config.lr * (1 - float(curr_iter) / config.iter_num) ** config.lr_decay
            original, haze, depth = data
            batch_size = config.batch_size
            original = original.cuda()
            haze = haze.cuda()
            depth = depth.cuda()
            optimizer.zero_grad()
            sr_img, depth_pred, sr_mask = net(haze, depth)
            # 使用网络输出的掩码
            mask = sr_mask
            # 去雾+超分损失
            loss_dehaze = Char_loss(sr_img, original) + 0.8 * (Lapl_loss(sr_img, original) + Vgg_loss(sr_img, original))
            loss_sr = (Char_loss(sr_img, original) * mask).mean() + 0.8 * ((Lapl_loss(sr_img, original) * mask).mean() + (Vgg_loss(sr_img, original) * mask).mean())
            # 深度预测损失
            loss_depth = Char_loss(depth_pred, depth) + 0.8 * (Lapl_loss(depth_pred, depth) + Vgg_loss(depth_pred.repeat(1,3,1,1), depth.repeat(1,3,1,1)))
            # 联合损失计算
            loss = loss_dehaze + config.sr_weight * loss_sr + config.depth_weight * loss_depth
            
            # YOLO检测反馈（每100步检测一次）
            if curr_iter % 100 == 0 and hasattr(net, 'detect_vehicles'):
                try:
                    # 检测车辆
                    vehicle_detected, vehicle_count, vehicle_boxes = net.detect_vehicles(sr_img)
                    
                    # 使用权重调度器更新权重（考虑车辆数量和质量）
                    new_sr_weight = weight_scheduler.update_weight(vehicle_detected, vehicle_count, vehicle_boxes)
                    config.sr_weight = new_sr_weight
                    
                    if vehicle_detected:
                        avg_confidence = sum(v['confidence'] for v in vehicle_boxes) / len(vehicle_boxes)
                        print(f"[检测到{vehicle_count}辆车辆, 平均置信度{avg_confidence:.3f}] 调整超分权重: {config.sr_weight:.4f}")
                        if vehicle_count > 1:
                            print(f"  多车辆检测详情:")
                            for i, vehicle in enumerate(vehicle_boxes):
                                print(f"    车辆{i+1}: 类别{vehicle['class']}, 置信度{vehicle['confidence']:.3f}, 位置{vehicle['center']}")
                    else:
                        # 显示连续未检测次数和智能调整策略
                        consecutive_count = weight_scheduler.consecutive_no_detection
                        if consecutive_count <= 5:
                            strategy = "正常增加"
                        elif consecutive_count <= 10:
                            strategy = "减缓增加"
                        elif consecutive_count <= 15:
                            strategy = "进一步减缓"
                        else:
                            strategy = "停止增加(小目标)"
                        print(f"[未检测到车辆] 连续{consecutive_count}次未检测, 策略:{strategy}, 权重: {config.sr_weight:.4f}")
                except Exception as e:
                    print(f"YOLO检测失败: {e}")
            
            loss.backward()
            optimizer.step()
            train_loss_record.update(loss.data, batch_size)
            curr_iter += 1
            # tqdm进度条显示当前损失和权重
            pbar.set_postfix({
                "loss": f"{train_loss_record.avg:.6f}",
                "sr_weight": f"{config.sr_weight:.4f}"
            })
            log = '[iter %d], [train loss %.9f], [lr %.13f]' % (curr_iter, train_loss_record.avg, optimizer.param_groups[0]['lr'])
            print(log)
            open(log_path, 'a').write(log + '\n')
            if (curr_iter + 1) % config.snapshot_epoch == 0:
                torch.save(net.state_dict(), os.path.join(config.checkpoint, ('%d.pth' % (curr_iter + 1))))
                torch.save(optimizer.state_dict(), os.path.join(config.checkpoint, ('%d_optim.pth' % (curr_iter + 1))))
            if curr_iter > config.iter_num:
                return

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default='./SYNTHEIC/')
    parser.add_argument('--checkpoint', type=str, default='./checkpoint')
    parser.add_argument('--log_name', type=str, default='depth_record.txt')
    parser.add_argument('--iter_num', type=int, default=100000)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--lr_decay', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--img_size', type=list, default=[1024, 512], help='resized img size [w, h]')
    parser.add_argument('--snapshot_epoch', type=int, default=10000)
    parser.add_argument('--sr_weight', type=float, default=1.0, help='超分损失权重')
    parser.add_argument('--depth_weight', type=float, default=1.0, help='深度预测损失权重')
    config = parser.parse_args()
    train(config)
