"""独立注册，避免改变旧MELD和MOSI数据入口。"""
from minigpt4.common.registry import registry
from minigpt4.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from minigpt4.datasets.datasets.meld_single import MELDSingleDataset

@registry.register_builder('meld_single')
class MELDSingleBuilder(BaseDatasetBuilder):
    DATASET_CONFIG_DICT={'default':'configs/datasets/cuemo/meld_single.yaml'}

    def _download_data(self):
        # 本地固定清单，不触发数据下载。
        pass

    def build(self):
        info=self.config.build_info
        return {split:MELDSingleDataset(info[f'{split}_json'],info.missing_mode,info.get(f'{split}_limit',0))
                for split in ['train','valid','test']}
