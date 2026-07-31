import logging

from minigpt4.common.registry import registry
from minigpt4.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from minigpt4.datasets.datasets.mosi_gt_desc import MOSIGTDescriptionSentimentDataset


@registry.register_builder("mosi_gt_desc_sentiment")
class MOSIGTDescriptionSentimentBuilder(BaseDatasetBuilder):
    dataset_cls = MOSIGTDescriptionSentimentDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/cuemo/mosi_gt_desc.yaml",
    }

    def build(self):
        build_info = self.config.build_info
        datasets = {}
        logging.info("Building MOSI GT Description Sentiment datasets...")

        # 默认仍只构建训练集和验证集，确保旧训练命令的行为不发生变化。
        # 正式测试时可通过 build_info.splits=[train,test] 显式启用 test。
        requested_splits = getattr(build_info, "splits", ["train", "valid"])
        if isinstance(requested_splits, str):
            requested_splits = [
                split.strip() for split in requested_splits.split(",") if split.strip()
            ]
        splits = list(dict.fromkeys(requested_splits))
        unsupported_splits = set(splits) - {"train", "valid", "test"}
        if unsupported_splits:
            raise ValueError(
                f"Unsupported MOSI GT-description splits: {sorted(unsupported_splits)}"
            )

        for split in splits:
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
