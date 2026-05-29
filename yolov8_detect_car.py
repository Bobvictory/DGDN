import os
from ultralytics import YOLO
from PIL import Image
import argparse
import numpy as np

def detect_cars(input_path, output_path, model_path='visDrone.pt', conf=0.25):
    # 加载VisDrone微调后的YOLOv8模型
    model = YOLO(model_path)
    if os.path.isdir(input_path):
        img_list = [os.path.join(input_path, f) for f in os.listdir(input_path)
                    if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    else:
        img_list = [input_path]
    os.makedirs(output_path, exist_ok=True)
    # VisDrone数据集类别：0-person, 1-people, 2-bicycle, 3-car, 4-van, 5-truck, 6-tricycle, 7-awning-tricycle, 8-bus, 9-motor
    # 车辆相关类别：3-car, 4-van, 5-truck, 8-bus
    car_classes = [3, 4, 5, 8]  # car, van, truck, bus
    for img_path in img_list:
        img = Image.open(img_path).convert('RGB')
        results = model(img, conf=conf)
        for r in results:
            if len(r.boxes) == 0:
                # 没有检测到任何目标，直接保存原图
                save_path = os.path.join(output_path, os.path.basename(img_path))
                img.save(save_path)
                print(f"No detections in {img_path}, saved original image to {save_path}")
                continue
            # 只保留车辆相关类别
            clss = r.boxes.cls.cpu().numpy()
            mask = np.isin(clss.astype(int), car_classes)
            xyxy = r.boxes.xyxy.cpu().numpy()[mask]
            confs = r.boxes.conf.cpu().numpy()[mask]
            clss = clss[mask]
            # 可视化：只画需要的框
            from ultralytics.utils.plotting import Annotator
            annotator = Annotator(np.array(img))
            txt_lines = []
            for box, score, cls_id in zip(xyxy, confs, clss):
                label = f'{model.model.names[int(cls_id)]} {score:.2f}'
                annotator.box_label(box, label)
                # 保存检测框信息
                x1, y1, x2, y2 = [int(x) for x in box]
                txt_lines.append(f'{model.model.names[int(cls_id)]} {score:.4f} {x1} {y1} {x2} {y2}')
            result_img = annotator.result()
            # 转为PIL Image再保存
            result_img = Image.fromarray(result_img)
            save_path = os.path.join(output_path, os.path.basename(img_path))
            result_img.save(save_path)
            print(f"Processed {img_path}, result saved to {save_path}")
            # 保存检测框txt
            if txt_lines:
                txt_path = os.path.splitext(save_path)[0] + '.txt'
                with open(txt_path, 'w') as f:
                    f.write('\n'.join(txt_lines))
                print(f"Detection boxes saved to {txt_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='输入图片或文件夹路径')
    parser.add_argument('--output', type=str, required=True, help='检测结果保存文件夹')
    parser.add_argument('--model', type=str, default='visDrone.pt', help='VisDrone微调后的YOLOv8权重文件')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    args = parser.parse_args()
    detect_cars(args.input, args.output, args.model, args.conf)


# python yolov8_detect_car.py \
#   --input /Users/liuenze/Downloads/0009_0003.jpg
#   --output /Users/liuenze/Downloads
#   --model visDrone.pt \
#   --conf 0.25