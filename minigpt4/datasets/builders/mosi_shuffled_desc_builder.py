import logging

from minigpt4.common.registry import registry
from minigpt4.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from minigpt4.datasets.datasets.mosi_shuffled_desc import MOSIShuffledDescriptionSentimentDataset


@registry.register_builder("mosi_shuffled_desc_sentiment")
class MOSIShuffledDescriptionSentimentBuilder(BaseDatasetBuilder):
    dataset_cls = MOSIShuffledDescriptionSentimentDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/cuemo/mosi_shuffled_desc.yaml",
    }

    def build(self):
        build_info = self.config.build_info
        datasets = {}
        logging.info("Building MOSI Shuffled Description Sentiment datasets...")

        # 默认仍只构建训练集和验证集，避免影响已经完成的训练实验。
        # 正式测试脚本会显式传入 [train,test]，从而创建 test data_loader。
        requested_splits = getattr(build_info, "splits", ["train", "valid"])
        if isinstance(requested_splits, str):
            requested_splits = [
                split.strip() for split in requested_splits.split(",") if split.strip()
            ]
        splits = list(dict.fromkeys(requested_splits))
        unsupported_splits = set(splits) - {"train", "valid", "test"}
        if unsupported_splits:
            raise ValueError(
                "Unsupported MOSI shuffled-description splits: "
                f"{sorted(unsupported_splits)}"
            )

        for split in splits:
            jsonl_path = getattr(build_info, f"{split}_jsonl")
            audio_feat_dir = getattr(build_info, f"{split}_audio_feat_dir", None)
            vision_feat_dir = getattr(build_info, f"{split}_vision_feat_dir", None)
            shuffle_offset = getattr(build_info, "shuffle_offset", 1)
            shuffle_strategy = getattr(build_info, "shuffle_strategy", "cross_video")

            datasets[split] = self.dataset_cls(
                jsonl_path=jsonl_path,
                missing_mode=build_info.missing_mode,
                audio_feat_dir=audio_feat_dir,
                vision_feat_dir=vision_feat_dir,
                shuffle_offset=shuffle_offset,
                shuffle_strategy=shuffle_strategy,
            )

            logging.info(
                f"Loaded {split} set from {jsonl_path}, "
                f"samples: {len(datasets[split])}, "
                f"missing_mode: {build_info.missing_mode}, "
                f"shuffle_offset: {shuffle_offset}, "
                f"shuffle_strategy: {shuffle_strategy}, "
                f"audio_feat_dir: {audio_feat_dir}, "
                f"vision_feat_dir: {vision_feat_dir}"
            )

        return datasets
