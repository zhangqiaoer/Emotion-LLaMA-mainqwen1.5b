import logging

from minigpt4.common.registry import registry
from minigpt4.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from minigpt4.datasets.datasets.mosi_direct import MOSIDirectSentimentDataset


@registry.register_builder("mosi_direct_sentiment")
class MOSIDirectSentimentBuilder(BaseDatasetBuilder):
    dataset_cls = MOSIDirectSentimentDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/cuemo/mosi_direct.yaml",
        "mosei": "configs/datasets/cuemo/mosei_direct.yaml",
    }

    def build(self):
        build_info = self.config.build_info
        datasets = {}
        logging.info("Building MOSI Direct Sentiment datasets...")

        for split in ["train", "valid", "test"]:
            jsonl_path = getattr(build_info, f"{split}_jsonl")
            audio_feat_dir = getattr(build_info, f"{split}_audio_feat_dir", None)
            vision_feat_dir = getattr(build_info, f"{split}_vision_feat_dir", None)

            datasets[split] = self.dataset_cls(
                jsonl_path=jsonl_path,
                missing_mode=build_info.missing_mode,
                audio_feat_dir=audio_feat_dir,
                vision_feat_dir=vision_feat_dir,
            )

            logging.info(
                f"Loaded {split} set from {jsonl_path}, "
                f"samples: {len(datasets[split])}, "
                f"missing_mode: {build_info.missing_mode}, "
                f"audio_feat_dir: {audio_feat_dir}, "
                f"vision_feat_dir: {vision_feat_dir}"
            )

        return datasets
