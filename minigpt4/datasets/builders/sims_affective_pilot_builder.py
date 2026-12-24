import logging

from minigpt4.common.registry import registry
from minigpt4.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from minigpt4.datasets.datasets.sims_affective_pilot import SIMSAffectivePilotDataset


@registry.register_builder("sims_affective_pilot")
class SIMSAffectivePilotBuilder(BaseDatasetBuilder):
    dataset_cls = SIMSAffectivePilotDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/cuemo/sims_affective_pilot.yaml",
    }

    def build(self):
        build_info = self.config.build_info
        datasets = {}
        logging.info("Building SIMS affective pilot datasets...")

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
                f"Loaded {split} affective pilot set from {jsonl_path}, "
                f"samples: {len(datasets[split])}, missing_mode: {build_info.missing_mode}"
            )

        return datasets
