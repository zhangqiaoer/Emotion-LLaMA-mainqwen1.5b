import logging

from minigpt4.common.registry import registry
from minigpt4.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from minigpt4.datasets.datasets.sims_affective_pilot_v2 import SIMSAffectivePilotV2Dataset


@registry.register_builder("sims_affective_pilot_v2")
class SIMSAffectivePilotV2Builder(BaseDatasetBuilder):
    dataset_cls = SIMSAffectivePilotV2Dataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/cuemo/sims_affective_pilot_v2.yaml",
    }

    def build(self):
        build_info = self.config.build_info
        datasets = {}
        logging.info("Building SIMS affective pilot v2 datasets...")

        for split in ["train", "valid"]:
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
                f"Loaded {split} affective pilot v2 set from {jsonl_path}, "
                f"samples: {len(datasets[split])}, missing_mode: {build_info.missing_mode}"
            )

        return datasets
