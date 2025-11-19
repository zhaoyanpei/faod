# 文件: /data32/yanpei.zhao/FAOD_recurrence/data/data_module/ev_img_data_moudle.py
# (基于原版，添加了适配 rgb_tsd_png 的最小化修改)

from functools import partial
from typing import Any, Dict, Optional, Union, List, Tuple
import math
import pytorch_lightning as pl
from omegaconf import DictConfig, omegaconf # 导入 omegaconf
from torch.utils.data import DataLoader, Dataset
import torch
from torch.utils.data.dataloader import default_collate
from warnings import warn

# --- 导入原版 FAOD 依赖 ---
from data.ev_img_dataloader.collate import custom_collate_rnd, custom_collate_streaming
from data.ev_img_dataloader.dataset_rnd import build_random_access_dataset, get_weighted_random_sampler, CustomConcatDataset
from data.ev_img_dataloader.dataset_streaming import build_streaming_dataset
from data.utils.spatial import get_dataloading_hw
from data.utils.types import DatasetMode, DatasetSamplingMode, DataType
from data.ev_img_dataloader.labels import ObjectLabels, SparselyBatchedObjectLabels # <-- 导入我们需要的类

# --- 导入我们的自定义 Dataset ---
from data.lazy_loader import RgbTsdLazyDataset

# --- vvvvvv 这是我们的新适配器 vvvvvv ---
def rgb_tsd_collate_fn(batch: List[Dict[str, Any]], input_size_hw: Tuple[int, int]) -> Dict[str, Any]:
    """
    适配器: 将 RgbTsdLazyDataset 的输出 (List[Dict]) 
    转换为 detection_fusion.py 期望的复杂数据结构 (DataType)。
    """
    H, W = input_size_hw # (256, 352)
    
    # 1. 堆叠图像和事件 (使用 default_collate)
    images = []
    events = []
    labels_list_norm = [] # 存储 (Ni, 5) 归一化标签
    
    if not isinstance(batch, list) or (batch and not isinstance(batch[0], dict)):
        warn(f"collate_fn rcvd unexpected batch type {type(batch)}. Skipping.", RuntimeWarning, stacklevel=2)
        # 返回一个空的、但结构正确的批次，以防止崩溃
        return {
            'data': {
                DataType.EV_REPR: [torch.empty(0)],
                DataType.IMAGE: [torch.empty(0)],
                DataType.OBJLABELS_SEQ: [SparselyBatchedObjectLabels([])],
                DataType.IS_FIRST_SAMPLE: torch.empty(0, dtype=torch.bool)
            },
            'worker_id': 0
        }

    for item in batch:
        images.append(item['image']) # (C, H, W)
        events.append(item['events']) # (C, H, W)
        labels_list_norm.append(item['labels']) # (Ni, 5) [cls, cxN, cyN, wN, hN]
        
    collated_images = default_collate(images) # (B, C, H, W)
    collated_events = default_collate(events) # (B, C, H, W)
    
    # 2. 转换标签 -> List[Optional[ObjectLabels]]
    batch_obj_labels: List[Optional[ObjectLabels]] = []
    for labels_norm in labels_list_norm: 
        Ni = labels_norm.shape[0]
        
        if Ni == 0:
            batch_obj_labels.append(None) # 原版 FAOD 使用 None 来表示空标签
            continue
            
        # 创建 ObjectLabels 期望的 (Ni, 6) [t, x_tl, y_tl, w, h, class_id] 绝对坐标张量
        labels_obj_base = torch.zeros((Ni, 6), dtype=torch.float32)
        
        labels_obj_base[:, 0] = 0.0 # 't'
        labels_obj_base[:, 5] = labels_norm[:, 0] # 'class_id'
        
        # 反归一化
        cx_abs = labels_norm[:, 1] * W
        cy_abs = labels_norm[:, 2] * H
        w_abs  = labels_norm[:, 3] * W
        h_abs  = labels_norm[:, 4] * H
        
        labels_obj_base[:, 1] = cx_abs - (w_abs / 2.0) # 'x' (top-left)
        labels_obj_base[:, 2] = cy_abs - (h_abs / 2.0) # 'y' (top-left)
        labels_obj_base[:, 3] = w_abs # 'w'
        labels_obj_base[:, 4] = h_abs # 'h'
        
        # 创建 ObjectLabels 实例
        obj_labels_instance = ObjectLabels(object_labels=labels_obj_base, input_size_hw=input_size_hw)
        
        obj_labels_instance.clamp_to_frame_()
        obj_labels_instance.remove_flat_labels_()
        
        if len(obj_labels_instance) == 0:
             batch_obj_labels.append(None)
        else:
             batch_obj_labels.append(obj_labels_instance)
            
    # 3. 包装成 SparselyBatchedObjectLabels
    sparse_batch = SparselyBatchedObjectLabels(batch_obj_labels)
    
    # 4. 包装成 seq_len=1 的列表
    sparse_obj_labels_seq = [sparse_batch]
    
    # 5. 创建 'is_first_sample'
    batch_size = len(batch)
    is_first_sample = torch.ones(batch_size, dtype=torch.bool)
    
    # 6. 构建 data_dict
    data_dict = {
        DataType.EV_REPR: [collated_events],
        DataType.IMAGE: [collated_images],
        DataType.OBJLABELS_SEQ: sparse_obj_labels_seq,
        DataType.IS_FIRST_SAMPLE: is_first_sample,
    }
    
    # 7. --- 最终修正：返回原版 detection_fusion 期望的格式 ---
    return {'data': data_dict, 'worker_id': 0}
# --- ^^^^^^ 适配器结束 ^^^^^^ ---


# --- vvvvvv 修正后的 get_dataloader_kwargs vvvvvv ---
def get_dataloader_kwargs(dataset: Union[Dataset, CustomConcatDataset],
                          sampling_mode: DatasetSamplingMode,
                          dataset_mode: DatasetMode,
                          dataset_config: DictConfig,
                          batch_size: int,
                          num_workers: int) -> Dict[str, Any]:
    
    # --- 核心修正：拦截我们的数据集 ---
    if dataset_config.name == 'rgb_tsd_png':
        is_train = (dataset_mode == DatasetMode.TRAIN)
        
        # (H, W) - 硬编码
        input_hw = (256, 352) 
        
        return dict(
            dataset=dataset,
            batch_size=batch_size, # 使用整数 batch_size
            shuffle=(is_train), # 训练时 shuffle
            num_workers=num_workers,
            pin_memory=False,
            drop_last=(is_train), # 训练时 drop_last
            collate_fn=partial(rgb_tsd_collate_fn, input_size_hw=input_hw), # <--- 使用我们的适配器
        )
    # --- ^^^^^^ 修正结束 ^^^^^^ ---

    # --- 原版 FAOD 逻辑 (保持不变) ---
    if dataset_mode == DatasetMode.TRAIN:
        if sampling_mode == DatasetSamplingMode.STREAM:
            return dict(
                dataset=dataset,
                batch_size=None,
                shuffle=False, 
                num_workers=num_workers,
                pin_memory=False,
                drop_last=False, 
                collate_fn=custom_collate_streaming,
            )
        if sampling_mode == DatasetSamplingMode.RANDOM:
            use_weighted_rnd_sampling = dataset_config.train.random.get('weighted_sampling', False) # 安全获取
            sampler = None
            if use_weighted_rnd_sampling and isinstance(dataset, CustomConcatDataset):
                 sampler = get_weighted_random_sampler(dataset)
            
            return dict(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=sampler is None,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=False,
                drop_last=True, 
                collate_fn=custom_collate_rnd,
            )
        raise NotImplementedError
    elif dataset_mode in (DatasetMode.VALIDATION, DatasetMode.TESTING):
        if sampling_mode == DatasetSamplingMode.STREAM:
            return dict(
                dataset=dataset,
                batch_size=None,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=False,
                drop_last=False, 
                collate_fn=custom_collate_streaming,
            )
        if sampling_mode == DatasetSamplingMode.RANDOM:
            return dict(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=False,
                drop_last=True, 
                collate_fn=custom_collate_rnd,
            )
        raise NotImplementedError
    raise NotImplementedError
# --- ^^^^^^ 修正后的 get_dataloader_kwargs ^^^^^^ ---


class DataModule(pl.LightningDataModule):
    def __init__(self,
                 dataset_config: DictConfig,
                 num_workers_train: int,
                 num_workers_eval: int,
                 batch_size_train: int,
                 batch_size_eval: int):
        super().__init__()
        assert num_workers_train >= 0
        assert num_workers_eval >= 0
        assert batch_size_train >= 1
        assert batch_size_eval >= 1

        self.dataset_config = dataset_config
        self.train_sampling_mode = dataset_config.train.sampling
        self.eval_sampling_mode = dataset_config.eval.sampling

        assert self.train_sampling_mode in iter(DatasetSamplingMode)
        assert self.eval_sampling_mode in (DatasetSamplingMode.STREAM, DatasetSamplingMode.RANDOM)

        self.overall_batch_size_train = batch_size_train
        self.overall_batch_size_eval = batch_size_eval
        self.overall_num_workers_train = num_workers_train
        self.overall_num_workers_eval = num_workers_eval

        self.train_transforms = None
        self.val_transforms = None
        self.test_transforms = None

        if self.eval_sampling_mode == DatasetSamplingMode.STREAM:
            self.build_eval_dataset = partial(build_streaming_dataset,
                                              batch_size=self.overall_batch_size_eval,
                                              num_workers=self.overall_num_workers_eval)
        elif self.eval_sampling_mode == DatasetSamplingMode.RANDOM:
            self.build_eval_dataset = build_random_access_dataset
        else:
            raise NotImplementedError

        self.sampling_mode_2_dataset = dict()
        self.sampling_mode_2_train_workers = dict()
        self.sampling_mode_2_train_batch_size = dict()
        self.validation_dataset = None
        self.test_dataset = None


    def get_dataloading_hw(self):
        return get_dataloading_hw(dataset_config=self.dataset_config)

    def set_mixed_sampling_mode_variables_for_train(self):
        # ... (原版代码保持不变) ...
        assert self.overall_batch_size_train >= 2
        assert self.overall_num_workers_train >= 2
        weight_random = self.dataset_config.train.mixed.w_random
        weight_stream = self.dataset_config.train.mixed.w_stream
        assert weight_random > 0
        assert weight_stream > 0
        bs_rnd = min(round(self.overall_batch_size_train * weight_random / (weight_stream + weight_random)),
                     self.overall_batch_size_train - 1)
        bs_str = self.overall_batch_size_train - bs_rnd
        self.sampling_mode_2_train_batch_size[DatasetSamplingMode.RANDOM] = bs_rnd
        self.sampling_mode_2_train_batch_size[DatasetSamplingMode.STREAM] = bs_str
        workers_rnd = min(math.ceil(self.overall_num_workers_train * bs_rnd / self.overall_batch_size_train),
                            self.overall_num_workers_train - 1)
        workers_str = self.overall_num_workers_train - workers_rnd
        self.sampling_mode_2_train_workers[DatasetSamplingMode.RANDOM] = workers_rnd
        self.sampling_mode_2_train_workers[DatasetSamplingMode.STREAM] = workers_str
        print(f'[Train] Local batch size for:\nstream sampling:\t{bs_str}\nrandom sampling:\t{bs_rnd}\n'
              f'[Train] Local num workers for:\nstream sampling:\t{workers_str}\nrandom sampling:\t{workers_rnd}')


    # --- vvvvvv 替换 setup 函数 vvvvvv ---
    def setup(self, stage: Optional[str] = None) -> None:
        
        # --- 这是我们为 rgb_tsd_png 添加的新逻辑 ---
        if self.dataset_config.name == 'rgb_tsd_png':
            
            # 1. 检查 'fit' (训练 + 验证)
            if stage == 'fit' or stage is None:
                train_img_path = self.dataset_config.get('train_img_path')
                train_label_path = self.dataset_config.get('train_label_path')
                val_img_path = self.dataset_config.get('val_img_path')
                val_label_path = self.dataset_config.get('val_label_path')

                if not all([train_img_path, train_label_path, val_img_path, val_label_path]):
                    raise ValueError("Config 'rgb_tsd_png' is missing train/val paths.")

                self.train_dataset = RgbTsdLazyDataset(
                    img_root=train_img_path,
                    label_root=train_label_path,
                    transforms=self.train_transforms # 传入 None
                )
                self.validation_dataset = RgbTsdLazyDataset(
                    img_root=val_img_path,
                    label_root=val_label_path,
                    transforms=self.val_transforms # 传入 None
                )
                
                # --- 关键：填充原版代码期望的字典 ---
                self.sampling_mode_2_dataset[DatasetSamplingMode.STREAM] = self.train_dataset
                self.sampling_mode_2_train_workers[DatasetSamplingMode.STREAM] = self.overall_num_workers_train
                self.sampling_mode_2_train_batch_size[DatasetSamplingMode.STREAM] = self.overall_batch_size_train
                
                print("已成功加载 RgbTsdLazyDataset 用于训练和验证。")

            # 2. 检查 'test'
            if stage == 'test' or stage is None:
                test_img_path = self.dataset_config.get('test_img_path')
                test_label_path = self.dataset_config.get('test_label_path')
                
                if test_img_path and test_label_path:
                    self.test_dataset = RgbTsdLazyDataset(
                        img_root=test_img_path,
                        label_root=test_label_path,
                        transforms=self.test_transforms # 传入 None
                    )
                    print("已成功加载 RgbTsdLazyDataset 用于测试。")
                else:
                    if stage == 'test' or stage is None:
                        print("未提供测试集路径 ('test_img_path'/'test_label_path')，跳过加载测试集。")
            
        # --- 原版逻辑 (用于 dsec, pku_fusion 等) ---
        else:
            if stage == 'fit':
                if self.train_sampling_mode == DatasetSamplingMode.MIXED:
                    self.set_mixed_sampling_mode_variables_for_train()
                else:
                    self.sampling_mode_2_train_workers[self.train_sampling_mode] = self.overall_num_workers_train
                    self.sampling_mode_2_train_batch_size[self.train_sampling_mode] = self.overall_batch_size_train
                
                if self.train_sampling_mode in (DatasetSamplingMode.RANDOM, DatasetSamplingMode.MIXED):
                    self.sampling_mode_2_dataset[DatasetSamplingMode.RANDOM] = \
                        build_random_access_dataset(dataset_mode=DatasetMode.TRAIN, dataset_config=self.dataset_config)
                if self.train_sampling_mode in (DatasetSamplingMode.STREAM, DatasetSamplingMode.MIXED):
                    self.sampling_mode_2_dataset[DatasetSamplingMode.STREAM] = \
                        build_streaming_dataset(
                            dataset_mode=DatasetMode.TRAIN, dataset_config=self.dataset_config,
                            batch_size=self.sampling_mode_2_train_batch_size[DatasetSamplingMode.STREAM],
                            num_workers=self.sampling_mode_2_train_workers[DatasetSamplingMode.STREAM])

                self.validation_dataset = self.build_eval_dataset(dataset_mode=DatasetMode.VALIDATION,
                                                                  dataset_config=self.dataset_config)
            elif stage == 'validate':
                self.validation_dataset = self.build_eval_dataset(dataset_mode=DatasetMode.VALIDATION,
                                                                  dataset_config=self.dataset_config)
            elif stage == 'test':
                self.test_dataset = self.build_eval_dataset(dataset_mode=DatasetMode.TESTING,
                                                            dataset_config=self.dataset_config)
            else:
                raise NotImplementedError
    # --- ^^^^^^ 替换 setup 函数 ^^^^^^ ---

    # --- train_dataloader, val_dataloader, test_dataloader 保持原版不变 ---
    def train_dataloader(self):
        train_loaders = dict()
        for sampling_mode, dataset in self.sampling_mode_2_dataset.items():
            train_loaders[sampling_mode] = DataLoader(
                **get_dataloader_kwargs(dataset=dataset, sampling_mode=sampling_mode, dataset_mode=DatasetMode.TRAIN,
                                        dataset_config=self.dataset_config,
                                        batch_size=self.sampling_mode_2_train_batch_size[sampling_mode],
                                        num_workers=self.sampling_mode_2_train_workers[sampling_mode]))
        if len(train_loaders) == 1:
            train_loaders = next(iter(train_loaders.values()))
            return train_loaders
        assert len(train_loaders) == 2
        return train_loaders

    def val_dataloader(self):
        return DataLoader(**get_dataloader_kwargs(
            dataset=self.validation_dataset, sampling_mode=self.eval_sampling_mode, dataset_mode=DatasetMode.VALIDATION,
            dataset_config=self.dataset_config, batch_size=self.overall_batch_size_eval,
            num_workers=self.overall_num_workers_eval))

    def test_dataloader(self):
        if not hasattr(self, 'test_dataset') or self.test_dataset is None:
             print("Test dataset not loaded, returning None for test_dataloader.")
             return None
        return DataLoader(**get_dataloader_kwargs(
            dataset=self.test_dataset, sampling_mode=self.eval_sampling_mode, dataset_mode=DatasetMode.TESTING,
            dataset_config=self.dataset_config, batch_size=self.overall_batch_size_eval,
            num_workers=self.overall_num_workers_eval))