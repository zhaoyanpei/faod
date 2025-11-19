from omegaconf import DictConfig

from data.utils.types import DatasetType

_type_2_hw = {
    DatasetType.PKU_FUSION: (260, 346),
    DatasetType.DSEC: (480, 640),
    DatasetType.RGB_TSD_PNG: (256, 352)
}

_str_2_type = {
    'pku_fusion': DatasetType.PKU_FUSION,
    'dsec': DatasetType.DSEC,
    'rgb_tsd_png': DatasetType.RGB_TSD_PNG
}


def get_original_hw(dataset_type: DatasetType):
    return _type_2_hw[dataset_type]


def get_dataloading_hw(dataset_config: DictConfig):
    dataset_name = dataset_config.name
    hw = get_original_hw(dataset_type=_str_2_type[dataset_name])
    downsample_by_factor_2 = dataset_config.downsample_by_factor_2
    if downsample_by_factor_2:
        hw = tuple(x // 2 for x in hw)
    return hw
