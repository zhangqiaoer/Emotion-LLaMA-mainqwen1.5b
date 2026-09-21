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
        include_sentiment_in_answer = getattr(
            build_info, "include_sentiment_in_answer", True
        )
        generation_target_type = getattr(
            build_info, "generation_target_type", None
        )
        use_dynamic_spi_prompt = getattr(
            build_info, "use_dynamic_spi_prompt", False
        )
        preserve_temporal_features = getattr(
            build_info, "preserve_temporal_features", False
        )
        use_aligned_observed_evidence_prompt = getattr(
            build_info, "use_aligned_observed_evidence_prompt", False
        )
        prompt_ablation_variant = getattr(
            build_info, "prompt_ablation_variant", "legacy_append"
        )
        # 可选的离线 TGRF 描述映射；为空时完全保持旧数据流程。
        external_description_path = getattr(
            build_info, "external_description_path", None
        )

        logging.info("Building MOSI Imagination datasets...")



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
                generation_target_type=generation_target_type,
                external_description_path=external_description_path,
                use_dynamic_spi_prompt=use_dynamic_spi_prompt,
                preserve_temporal_features=preserve_temporal_features,
                use_aligned_observed_evidence_prompt=(
                    use_aligned_observed_evidence_prompt
                ),
                prompt_ablation_variant=prompt_ablation_variant,
            )

            logging.info(
                f"Loaded {split} set from {jsonl_path}, "
                f"samples: {len(datasets[split])}, "
                f"missing_mode: {build_info.missing_mode}, "
                f"include_sentiment_in_answer: {include_sentiment_in_answer}, "
                f"generation_target_type: {generation_target_type}, "
                f"use_dynamic_spi_prompt: {use_dynamic_spi_prompt}, "
                f"preserve_temporal_features: {preserve_temporal_features}, "
                f"use_aligned_observed_evidence_prompt: "
                f"{use_aligned_observed_evidence_prompt}, "
                f"prompt_ablation_variant: {prompt_ablation_variant}, "
                f"external_description_path: {external_description_path}, "
                f"audio_feat_dir: {audio_feat_dir}, "
                f"vision_feat_dir: {vision_feat_dir}"
            )

        return datasets
