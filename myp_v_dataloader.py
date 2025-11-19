import sys
import os
sys.path.append("/data32/yanpei.zhao/tianmoucv_preview")
from tianmoucv.data import TianmoucDataReader
import pandas as pd
import cv2

# %%
TM_root = "/data7/myp/Tianmouc_dataset_Metacam/bdd100k/Tianmouc_dataset_bdd100k_val"  # 这个目录下有若干{video_name}命名的文件夹，里面有cone和rod两个文件夹，即包含天眸的一段数据，有前后两帧COP和中间25帧AOP
csv_log_file ="/data32/yanpei.zhao/code_to_be_run/val_annotated.csv" # 这个文件是一个csv文件，格式是"Video Name,annotated cop idx,annotated aop idx" 即标注了每个视频片段中，哪一帧aop和真值标签是对齐的
gt_root = TM_root  # 这个目录下有若干 "C:\Users\Le{video_name}命名的文件夹，里面有若干命名为"{cop_idx:03d}_{aop_idx:02d}_gtResize.png"的文件，表示了天眸每一帧对应的rgb真值
labels_root = "/data8/myp/public_dataset/bdd100k_unzip/labels/100k/val"  # label在这个目录下 以{video_name}.json命名
bdd_100k_raw_img_gt = "/data8/myp/public_dataset/bdd100k_unzip/images/100k/val"  # 数据集原始图在这个目录下 以{video_name}.jpg命名

# 可以先看看这些例子 也可以"ls TM_root"选更多例子看
video_name = "b1c9c847-3bda4659"  # 在若干个数据样本中 选择一个样本
# video_name = "b266429a-83757042"
# video_name = "b3121071-461523a5"

# %%
def get_annotated_indices(csv_file: str, video_name: str):
    """
    给定CSV文件路径和视频名，返回对应的annotated cop idx和annotated aop idx。

    参数:
        csv_file (str): CSV文件路径
        video_name (str): Video Name字符串

    返回:
        tuple: (annotated_cop_idx, annotated_aop_idx)，如果找不到则返回None
    """
    df = pd.read_csv(csv_file)
    
    row = df[df['Video Name'] == video_name]
    
    if row.empty:
        return None  # 或抛出异常
    
    cop_idx = int(row['annotated cop idx'].values[0])
    aop_idx = int(row['annotated aop idx'].values[0])
    
    return cop_idx, aop_idx

# %%
# 读入一个视频片段的数据 注意由于天眸拍摄是左右镜像的 为了与标签相对应 要把天眸数据左右翻转
dataset = TianmoucDataReader(os.path.join(TM_root, video_name), N=1, camera_idx=0)
# dataset = TianmoucDataReader(TM_root, matchkey=video_name, N=1, camera_idx=0)
cop_idx, aop_idx = get_annotated_indices(csv_log_file, video_name)
sample = dataset[cop_idx]
print(os.path.join(TM_root, video_name))
print(sample)
print(cop_idx, aop_idx)
print(len(dataset))
F0 = sample["F0"].numpy()[:, ::-1, :]
F1 = sample["F1"].numpy()[:, ::-1, :]
tsd = sample["tsdiff"][:, aop_idx, ...].permute(1,2,0).numpy()[:, ::-1, :]
gt = cv2.imread(os.path.join(gt_root, video_name, f"{cop_idx:03d}_{aop_idx:02d}_gtResize.png"))
gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)[:, ::-1, :]
gt_raw = cv2.imread(os.path.join(bdd_100k_raw_img_gt, f"{video_name}.jpg"))
gt_raw = cv2.cvtColor(gt_raw, cv2.COLOR_BGR2RGB)

print(F0.shape, tsd.shape, gt.shape, tsd.max(), tsd.min())

# %%
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon

def vizDiff_BBG(diff_img, thresh=0, gain=1):
    """
    可视化一张差分图
    diff 例如一个SD通道 numpy格式的图 H*W 数据范围-1~1
    thresh 一个阈值[0,1] 小于阈值的认为是噪声，不显示
    gain 所有数据乘以gain后显示

    输出一个 numpy格式的 HWC的图
    """
    
    # 将 diff 限制在 [-1, 1] 范围内
    diff_img = np.clip(diff_img, -1, 1)
    h, w = diff_img.shape
    rgb_diff = np.zeros((3, h, w), dtype=diff_img.dtype)
    
    # 小于阈值的部分置零
    diff_img[np.abs(diff_img) < thresh] = 0
    diff_img = diff_img * gain
    diff_img = np.clip(diff_img, -1, 1)
    
    # 红绿版本
    # 对于负值，取其相反数后赋值到红色通道（索引 2）
    neg_mask = diff_img < 0
    rgb_diff[0, neg_mask] = -diff_img[neg_mask]
    # 对于正值，赋值到绿色通道（索引 1）
    pos_mask = diff_img > 0
    rgb_diff[1, pos_mask] = diff_img[pos_mask]

    # 将通道维度转换到最后一维，输出形状为 (h, w, 3)
    return np.transpose(rgb_diff, (1, 2, 0))

# 这是一个在给定图上打标签的函数
def visualize_bdd100k_label(json_path, img):
    """
    用于在给定图上打标签，用于可视化数据集
    json_path: 对应标签 json文件的路径
    img: numpy格式的 HWC形状的 一张图

    """
    # 加载 label json
    with open(json_path, 'r') as f:
        label_data = json.load(f)
    
    # 获取图像原始分辨率（BDD100K 原图一般是 1280x720）
    original_width = 1280
    original_height = 720
    
    # 获取 F0 的分辨率
    new_height, new_width = img.shape[:2]
    
    # 缩放因子
    scale_x = new_width / original_width
    scale_y = new_height / original_height

    # 创建绘图
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(img, cmap='gray' if img.ndim == 2 else None)

    for obj in label_data['frames'][0]['objects']:
        if 'box2d' in obj:
            box = obj['box2d']
            x1 = box['x1'] * scale_x
            y1 = box['y1'] * scale_y
            x2 = box['x2'] * scale_x
            y2 = box['y2'] * scale_y
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                     linewidth=1.5, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, y1, obj['category'], color='white', fontsize=6,
                    bbox=dict(facecolor='red', alpha=0.5))

        elif 'poly2d' in obj:
            points = []
            for pt in obj['poly2d']:
                x = pt[0] * scale_x
                y = pt[1] * scale_y
                points.append((x, y))
            polygon = Polygon(points, closed=True, edgecolor='blue', facecolor='none', linewidth=1.2)
            ax.add_patch(polygon)
            ax.text(points[0][0], points[0][1], obj['category'], color='white', fontsize=6,
                    bbox=dict(facecolor='blue', alpha=0.5))

    ax.set_title("BDD100K Label Visualization")
    ax.axis('off')
    plt.show()


# %%
visualize_bdd100k_label(os.path.join(labels_root, f"{video_name}.json"), F0)
visualize_bdd100k_label(os.path.join(labels_root, f"{video_name}.json"), gt)
visualize_bdd100k_label(os.path.join(labels_root, f"{video_name}.json"), gt_raw)
visualize_bdd100k_label(os.path.join(labels_root, f"{video_name}.json"), vizDiff_BBG(tsd[:,:,2], thresh=0.02, gain=4))


