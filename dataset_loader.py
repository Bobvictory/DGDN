import os
import torch.utils.data as data
from PIL import Image
import numpy as np

def npy_open(npy_path):
    npy = np.load(npy_path)
    depth = (npy * 255.0).astype(np.uint8)
    img = Image.fromarray(depth)
    return img

def get_all_files(root, suffix=('.jpg', '.png', '.jpeg')):
    file_list = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if f.lower().endswith(suffix):
                file_list.append(os.path.join(dirpath, f))
    return file_list

def get_dataset(root, is_train):
    original_path = os.path.join(root, 'original')
    haze_path = os.path.join(root, 'haze')
    depth_path = os.path.join(root, 'depth')

    original_list = get_all_files(original_path)
    haze_list = get_all_files(haze_path)

    # 用原图名（不带扩展名）为key
    orig_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in original_list}

    train_list = []
    for haze_p in haze_list:
        haze_name = os.path.splitext(os.path.basename(haze_p))[0]
        # haze_name 形如 0001_0002_1.0_1.0
        orig_key = '_'.join(haze_name.split('_')[:2])  # 0001_0002
        if orig_key in orig_dict:
            orig_p = orig_dict[orig_key]
            # depth路径
            depth_folder = orig_key.split('_')[0]
            depth_file = f"{orig_key}_pred.npy"
            dep_npy = os.path.join(depth_path, depth_folder, 'depth_npy', depth_file)
            if os.path.exists(dep_npy):
                train_list.append([orig_p, haze_p, dep_npy])
    return train_list

class ImageFolder(data.Dataset):
    def __init__(self, root, data_transform=None, is_train=True):
        self.root = root
        self.imgs = get_dataset(root, is_train)
        self.data_transform = data_transform

    def __getitem__(self, index):
        orig_path, haze_path, depth_path = self.imgs[index]
        original = Image.open(orig_path)
        haze = Image.open(haze_path)
        depth = npy_open(depth_path)
        if self.data_transform is not None:
            original, haze, depth = self.data_transform(original, haze, depth)
        return original, haze, depth

    def __len__(self):
        return len(self.imgs)
