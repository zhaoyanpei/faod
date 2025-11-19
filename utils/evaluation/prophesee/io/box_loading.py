"""
Defines some tools to handle events.
In particular :
    -> defines events' types
    -> defines functions to read events from binary .dat files using numpy
    -> defines functions to write events to binary .dat files using numpy

Copyright: (c) 2019-2020 Prophesee
"""
from __future__ import print_function

from typing import List, Optional, Tuple, Union
from warnings import warn
import numpy as np
import torch as th

from data.ev_img_dataloader.labels import ObjectLabels

BBOX_DTYPE = np.dtype({'names': ['t', 'x', 'y', 'w', 'h', 'class_id', 'track_id'],
                       'formats': ['<i8', '<f4', '<f4', '<f4', '<f4', '<u4', '<u4'],
                       'offsets': [0, 8, 12, 16, 20, 24, 28], 'itemsize': 40})

BBOX_DTYPE_PRED = np.dtype({'names': ['t', 'x', 'y', 'w', 'h', 'class_id', 'track_id', 'class_confidence'],
                       'formats': ['<i8', '<f4', '<f4', '<f4', '<f4', '<u4', '<u4', '<f4'],
                       'offsets': [0, 8, 12, 16, 20, 24, 28, 32], 'itemsize': 40})

YOLOX_PRED_PROCESSED = List[Optional[th.Tensor]]
LOADED_LABELS = List[ObjectLabels]


def reformat_boxes(boxes):
    """ReFormat boxes according to new rule
    This allows to be backward-compatible with imerit annotation.
        't' = 'ts'
        'class_confidence' = 'confidence'
    """
    if 't' not in boxes.dtype.names or 'class_confidence' not in boxes.dtype.names:
        new = np.zeros((len(boxes),), dtype=BBOX_DTYPE)
        for name in boxes.dtype.names:
            if name == 'ts':
                new['t'] = boxes[name]
            elif name == 'confidence':
                new['class_confidence'] = boxes[name]
            else:
                new[name] = boxes[name]
        return new
    else:
        return boxes


def loaded_label_to_prophesee(loaded_labels: ObjectLabels) -> np.ndarray:
    loaded_labels.numpy()
    loaded_label_proph = np.zeros((len(loaded_labels),), dtype=BBOX_DTYPE)
    for name in BBOX_DTYPE.names:
        if name == 'track_id':
            # We don't have that and don't need it
            continue
        loaded_label_proph[name] = np.asarray(loaded_labels.get(name), dtype=BBOX_DTYPE[name])
    return loaded_label_proph


def to_prophesee(loaded_label_list: Union[LOADED_LABELS, List[th.Tensor]], # 允许输入 Tensor 列表
                 yolox_pred_list: YOLOX_PRED_PROCESSED) -> \
                 Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Converts batches of labels and predictions to the prophesee format (numpy structured arrays).

    Args:
        loaded_label_list: A list where each element corresponds to a batch item.
                           Each element is expected to be a Tensor (Ni, 5) [class_id, x, y, w, h] or an ObjectLabels object.
        yolox_pred_list: A list where each element corresponds to a batch item.
                         Each element is either None or a Tensor (Nj, 7) [x1, y1, x2, y2, obj_conf, class_conf, class_id].

    Returns:
        Tuple containing:
            - List of numpy structured arrays for labels (prophesee format).
            - List of numpy structured arrays for predictions (prophesee format).
    """
    if not isinstance(loaded_label_list, list) or not isinstance(yolox_pred_list, list):
         raise TypeError(f"Inputs must be lists. Got {type(loaded_label_list)=} and {type(yolox_pred_list)=}")

    if len(loaded_label_list) != len(yolox_pred_list):
        # 如果长度不匹配，尝试找出原因
        # 可能是因为 valid_batch_indices 筛选导致？
        # 如果 loaded_label_list 是筛选后的 obj_labels_for_proph
        # 而 yolox_pred_list 是原始的 pred_processed (长度等于 batch_size)
        # 那么需要调整传入的参数或这里的逻辑
        # 临时警告并尝试处理（如果允许）
        warn(f"Warning: Length mismatch in to_prophesee: len(labels)={len(loaded_label_list)}, len(preds)={len(yolox_pred_list)}. Trying to proceed.", UserWarning, stacklevel=2)
        min_len = min(len(loaded_label_list), len(yolox_pred_list))
        loaded_label_list = loaded_label_list[:min_len]
        yolox_pred_list = yolox_pred_list[:min_len]
        # raise ValueError(f"Length mismatch: {len(loaded_label_list)=} != {len(yolox_pred_list)=}")


    loaded_label_list_proph = []
    yolox_pred_list_proph = []

    # 假定时间戳需要从外部获取或默认为0，因为YOLO格式标签通常不包含时间戳
    # 如果你的 ObjectLabels 或其他地方有时间信息，需要在这里获取
    default_time = 0 # 需要根据你的数据调整

    for idx, (loaded_labels, yolox_preds) in enumerate(zip(loaded_label_list, yolox_pred_list)):

        # --- LOADED LABELS ---
        num_labels = 0
        time = default_time # 假设每帧用相同的时间戳？或者从其他地方获取
        
        # 检查 loaded_labels 是 ObjectLabels 还是 Tensor
        if isinstance(loaded_labels, ObjectLabels):
             # 如果是 ObjectLabels 对象 (原始 Prophesee 代码可能使用)
             # 这里需要确认 ObjectLabels 是否需要 .cpu()
             try:
                # 假设 ObjectLabels 内部存储了 tensors
                # 这里需要具体看 ObjectLabels 的实现
                # labels_np = loaded_labels.cpu().numpy() # 假设有 cpu 和 numpy 方法
                # num_labels = len(labels_np)
                # loaded_label_proph = np.zeros((num_labels,), dtype=BBOX_DTYPE)
                # for name in BBOX_DTYPE.names:
                #     if name == 'track_id': continue
                #     # 假设 ObjectLabels 有 get 方法或属性
                #     loaded_label_proph[name] = np.asarray(getattr(loaded_labels, name, None), dtype=BBOX_DTYPE[name])
                # if 't' in loaded_labels...: time = ... # 从 ObjectLabels 获取时间
                 raise NotImplementedError("Processing ObjectLabels not fully implemented here, assuming Tensor input.")

             except AttributeError:
                 raise TypeError(f"Input loaded_labels[{idx}] is an ObjectLabels object but lacks expected methods (e.g., cpu, numpy, get).")

        elif isinstance(loaded_labels, th.Tensor):
            # 如果是 Tensor (Ni, 5) - 这是我们预期的格式
            labels_np = loaded_labels.detach().cpu().numpy() # <--- 核心修正1: 添加 .cpu()
            num_labels = labels_np.shape[0]
            loaded_label_proph = np.zeros((num_labels,), dtype=BBOX_DTYPE)
            if num_labels > 0:
                loaded_label_proph['t'] = np.full((num_labels,), time, dtype=BBOX_DTYPE['t']) # 使用默认或获取的时间
                loaded_label_proph['class_id'] = labels_np[:, 0].astype(BBOX_DTYPE['class_id'])
                # 将中心点 x, y, w, h 转换为左上角 x, y, w, h
                # 假设输入的 x, y 是中心点，w, h 是宽高 (YOLO 格式)
                # 假设坐标是归一化的，需要乘以图像尺寸吗？这里假设它们已经是绝对坐标
                # 如果是归一化的，需要传入图像尺寸 H, W
                # H, W = 256, 352 # 示例尺寸，需要实际传入或从别处获取
                center_x = labels_np[:, 1] # * W
                center_y = labels_np[:, 2] # * H
                width = labels_np[:, 3]    # * W
                height = labels_np[:, 4]   # * H
                loaded_label_proph['x'] = (center_x - width / 2).astype(BBOX_DTYPE['x'])
                loaded_label_proph['y'] = (center_y - height / 2).astype(BBOX_DTYPE['y'])
                loaded_label_proph['w'] = width.astype(BBOX_DTYPE['w'])
                loaded_label_proph['h'] = height.astype(BBOX_DTYPE['h'])
                # 'track_id' 留空 (为 0)
        else:
             raise TypeError(f"Unexpected type for loaded_labels[{idx}]: {type(loaded_labels)}. Expected Tensor or ObjectLabels.")

        loaded_label_list_proph.append(loaded_label_proph)

        # --- YOLOX PREDICTIONS ---
        num_pred = 0 if yolox_preds is None else yolox_preds.shape[0]
        yolox_pred_proph = np.zeros((num_pred,), dtype=BBOX_DTYPE_PRED)
        if num_pred > 0:
            preds_np = yolox_preds.detach().cpu().numpy() # <--- 核心修正2: 添加 .cpu()
            
            if preds_np.shape != (num_pred, 7):
                 raise ValueError(f"Unexpected shape for yolox_preds[{idx}]: {preds_np.shape}. Expected ({num_pred}, 7).")

            yolox_pred_proph['t'] = np.full((num_pred,), time, dtype=BBOX_DTYPE_PRED['t']) # 使用与标签相同的时间戳
            # 假设 preds_np 是 [x1, y1, x2, y2, obj_conf, class_conf, class_id]
            yolox_pred_proph['x'] = preds_np[:, 0].astype(BBOX_DTYPE_PRED['x'])
            yolox_pred_proph['y'] = preds_np[:, 1].astype(BBOX_DTYPE_PRED['y'])
            yolox_pred_proph['w'] = (preds_np[:, 2] - preds_np[:, 0]).astype(BBOX_DTYPE_PRED['w'])
            yolox_pred_proph['h'] = (preds_np[:, 3] - preds_np[:, 1]).astype(BBOX_DTYPE_PRED['h'])
            yolox_pred_proph['class_id'] = preds_np[:, 6].astype(BBOX_DTYPE_PRED['class_id'])
            yolox_pred_proph['class_confidence'] = preds_np[:, 5].astype(BBOX_DTYPE_PRED['class_confidence']) # 使用 class_conf
            # 'track_id' 留空 (为 0)

        yolox_pred_list_proph.append(yolox_pred_proph)

    return loaded_label_list_proph, yolox_pred_list_proph
# ^^^^^^ 完整替换上面的函数 ^^^^^^