import logging

from minigpt4.common.registry import registry
from minigpt4.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from minigpt4.datasets.datasets.sims import SIMSImaginationDataset


@registry.register_builder("sims_imagination")
class SIMSImaginationBuilder(BaseDatasetBuilder):
    dataset_cls = SIMSImaginationDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/cuemo/sims.yaml",
    }

    def build(self):
        build_info = self.config.build_info
        datasets = {}
        # 新路线显式关闭生成答案中的情感分数；默认 True 保持旧 SIMS
        # checkpoint 和旧配置的行为完全不变。
        include_sentiment_in_answer = getattr(
            build_info, "include_sentiment_in_answer", True
        )
        external_description_path = getattr(
            build_info, "external_description_path", None
        )
        logging.info("Building SIMS Imagination datasets...")

        for split in ["train", "valid", "test"]:
            jsonl_path = getattr(build_info, f"{split}_jsonl")
            audio_feat_dir = getattr(build_info, f"{split}_audio_feat_dir", None)
            vision_feat_dir = getattr(build_info, f"{split}_vision_feat_dir", None)

            datasets[split] = self.dataset_cls(
                jsonl_path=jsonl_path,
                missing_mode=build_info.missing_mode,
                audio_feat_dir=audio_feat_dir,
                vision_feat_dir=vision_feat_dir,
                include_sentiment_in_answer=include_sentiment_in_answer,
                external_description_path=external_description_path,
            )

            logging.info(
                f"Loaded {split} set from {jsonl_path}, "
                f"samples: {len(datasets[split])}, "
                f"missing_mode: {build_info.missing_mode}, "
                f"include_sentiment_in_answer: {include_sentiment_in_answer}, "
                f"external_description_path: {external_description_path}, "
                f"audio_feat_dir: {audio_feat_dir}, "
                f"vision_feat_dir: {vision_feat_dir}"
            )

        return datasets
