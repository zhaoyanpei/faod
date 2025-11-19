import os
from typing import Tuple

import math
from omegaconf import DictConfig, open_dict

from data.utils.spatial import get_dataloading_hw


def dynamically_modify_train_config(config: DictConfig):
    with open_dict(config):
        slurm_job_id = os.environ.get("SLURM_JOB_ID")
        if slurm_job_id and slurm_job_id != '':
            config.slurm_job_id = int(slurm_job_id)

        dataset_cfg = config.dataset

        dataset_name = dataset_cfg.name
        assert dataset_name in {'pku_fusion', 'dsec','rgb_tsd_png'}
        dataset_hw = get_dataloading_hw(dataset_config=dataset_cfg)

        # "mdl_cfg" 指向 "好" 的配置
        mdl_cfg = config.experiment.model

        dataset_cfg.model_type = mdl_cfg.backbone.type
        mdl_name = mdl_cfg.name
        
        if mdl_name == 'rnndet':
            backbone_cfg = mdl_cfg.backbone
            backbone_name = backbone_cfg.name
            if backbone_name == 'single_modal' or backbone_name == 'forward_fusion' or backbone_name == 'overall_fusion':
                partition_split_32 = backbone_cfg.partition_split_32
                assert partition_split_32 in (1, 2, 4)

                multiple_of = 32 * partition_split_32
                mdl_hw = _get_modified_hw_multiple_of(hw=dataset_hw, multiple_of=multiple_of)
                print(f'Set {backbone_name} backbone (height, width) to {mdl_hw}')
                backbone_cfg.in_res_hw = mdl_hw

                attention_cfg = backbone_cfg.stage.attention
                partition_size = tuple(x // (32 * partition_split_32) for x in mdl_hw)
                assert (mdl_hw[0] // 32) % partition_size[0] == 0, f'{mdl_hw[0]=}, {partition_size[0]=}'
                assert (mdl_hw[1] // 32) % partition_size[1] == 0, f'{mdl_hw[1]=}, {partition_size[1]=}'
                print(f'Set partition sizes: {partition_size}')
                attention_cfg.partition_size = partition_size
            else:
                print(f'{backbone_name=} not available')
                raise NotImplementedError
                
            # --- 这是修复的第1个点 ---
            # 从 "mdl_cfg" (好配置) 中读取 num_classes
            if dataset_name == 'pku_fusion':
                num_classes = 3
            elif dataset_name == 'dsec':
                num_classes = 8
            elif dataset_name == 'rgb_tsd_png':
                num_classes = mdl_cfg.head.get('num_classes', 10) # <--- 从 mdl_cfg 读取
            
            # 把 num_classes 应用到 "好" 的配置上
            mdl_cfg.head.num_classes = num_classes
            print(f'Set {num_classes=} for detection head')

            if backbone_cfg.type == 'event' or backbone_cfg.type == 'frame':
                dataset_cfg.data_augmentation.random.unpair.prob = 0
                dataset_cfg.data_augmentation.stream.unpair.prob = 0
        
        # 这是 'if mdl_name == 'rnndet':' 对应的 else
        else:
            print(f'{mdl_name=} not available')
            raise NotImplementedError
        
        # --- 这是修复的第2个点 ---
        # 在函数返回前，用 "好" 的配置覆盖 "坏" 的配置
        # 确保这个赋值在 if/else 逻辑块 *外面*
        config.model = config.experiment.model
        config.hardware = config.experiment.hardware
        config.logging.train.high_dim.enable = config.experiment.logging.train.high_dim.enable
        config.logging.validation.high_dim.enable = config.experiment.logging.validation.high_dim.enable

def _get_modified_hw_multiple_of(hw: Tuple[int, int], multiple_of: int) -> Tuple[int, ...]:
    assert isinstance(hw, tuple), f'{type(hw)=}, {hw=}'
    assert len(hw) == 2
    assert isinstance(multiple_of, int)
    assert multiple_of >= 1
    if multiple_of == 1:
        return hw
    new_hw = tuple(math.ceil(x / multiple_of) * multiple_of for x in hw)
    return new_hw
