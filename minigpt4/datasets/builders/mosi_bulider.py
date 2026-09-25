import logging

from minigpt4.common.registry import registry
from minigpt4.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset


@registry.register_builder("mosi_imagination")
class MOSIImaginationBuilder(BaseDatasetBuilder):
    """
    Builder for MOSI Multimodal Semantic Imagination Dataset
    """

    dataset_cls = MOSIImaginationDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/cuemo/mosi.yaml",
        "mosei": "configs/datasets/cuemo/mosei.yaml",
    }

    def build(self):
        build_info = self.config.build_info
        datasets = {}

        logging.info("Building MOSI Imagination datasets...")



        for split in ["train", "valid", "test"]:

            jsonl_path = getattr(build_info, f"{split}_jsonl")

            audio_feat_dir = getattr(build_info, f"{split}_audio_feat_dir", None)
            vision_feat_dir = getattr(build_info, f"{split}_vision_feat_dir", None)
            text_description_path = getattr(
                build_info, f"{split}_text_description_path", None
            )

            datasets[split] = self.dataset_cls(
                jsonl_path=jsonl_path,
                missing_mode=build_info.missing_mode,
                audio_feat_dir=audio_feat_dir,
                vision_feat_dir=vision_feat_dir,
                text_description_path=text_description_path,
                # 将训练配置真正传入 Dataset；原 Builder 忽略了这些开关，
                # 会导致新配置表面开启、实际仍走旧数据协议。
                include_sentiment_in_answer=getattr(
                    build_info, "include_sentiment_in_answer", True
                ),
                external_description_path=getattr(
                    build_info, "external_description_path", None
                ),
                use_dynamic_spi_prompt=getattr(
                    build_info, "use_dynamic_spi_prompt", False
                ),
                preserve_temporal_features=getattr(
                    build_info, "preserve_temporal_features", False
                ),
                use_aligned_observed_evidence_prompt=getattr(
                    build_info, "use_aligned_observed_evidence_prompt", False
                ),
                prompt_ablation_variant=getattr(
                    build_info, "prompt_ablation_variant", "legacy_append"
                ),
                generation_target_type=getattr(
                    build_info, "generation_target_type", None
                ),
            )

            logging.info(
                f"Loaded {split} set from {jsonl_path}, "
                f"samples: {len(datasets[split])}, "
                f"missing_mode: {build_info.missing_mode}, "
                f"audio_feat_dir: {audio_feat_dir}, "
                f"vision_feat_dir: {vision_feat_dir}"
            )

        return datasets
