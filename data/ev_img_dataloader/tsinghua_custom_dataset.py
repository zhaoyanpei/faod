# data/ev_img_dataloader/tsinghua_custom_dataset.py (修正版)
import os
import torch
import numpy as np
from torch.utils.data import Dataset
import tifffile  # <-- 导入新库

class TsinghuaCustomDataset(Dataset):
    def __init__(self, img_root, label_root, transform=None):
        super().__init__()
        self.img_root = img_root
        self.label_root = label_root
        self.transform = transform
        self.img_names = sorted([f for f in os.listdir(img_root) if f.endswith(('.tiff', '.tif'))])
        print(f"成功找到 {len(self.img_names)} 个图像文件。")

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, index):
        img_name = self.img_names[index]
        img_path = os.path.join(self.img_root, img_name)
        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(self.label_root, label_name)

        # vvvvvvvvvv 【【【【 使用 tifffile 读取 】】】】 vvvvvvvvvv
        image_6ch = tifffile.imread(img_path)
        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        if image_6ch is None:
            raise IOError(f"无法读取图像文件: {img_path}")

        # 假设 tifffile 读取后是 (H, W, C)
        if image_6ch.shape[0] == 6: # 如果是 (C, H, W)
             image_tensor_6ch = torch.from_numpy(image_6ch).float()
        else: # 如果是 (H, W, C)
             image_tensor_6ch = torch.from_numpy(image_6ch).float().permute(2, 0, 1)

        rgb_tensor = image_tensor_6ch[0:3, :, :]
        event_tensor = image_tensor_6ch[3:6, :, :]

        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = [float(x) for x in line.strip().split()]
                    labels.append(parts)
        labels_tensor = torch.tensor(labels, dtype=torch.float32)

        # vvvvvvvvvv 【【【【 返回字典 】】】】 vvvvvvvvvv
        sample = {
            'image': rgb_tensor,
            'events': event_tensor,
            'labels': labels_tensor
        }
        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

        if self.transform:
            sample = self.transform(sample)
        return sample