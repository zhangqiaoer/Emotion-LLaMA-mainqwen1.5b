import json
import os

import torch
from torch.utils.data import Dataset


class SIMSImaginationDataset(Dataset):
    MODE_CONFIG = {
        0: dict(visible=["text", "audio", "vision"], target=["text", "audio", "vision"]),
        1: dict(visible=["audio", "vision"], target=["text"]),
        2: dict(visible=["text", "vision"], target=["audio"]),
        3: dict(visible=["text", "audio"], target=["vision"]),
        4: dict(visible=["vision"], target=["text", "audio"]),
        5: dict(visible=["audio"], target=["text", "vision"]),
        6: dict(visible=["text"], target=["audio", "vision"]),
    }

    def __init__(
        self,
        jsonl_path,
        missing_mode,
        audio_feat_dir=None,
        vision_feat_dir=None,
        include_sentiment_in_answer=True,
        external_description_path=None,
    ):
        assert missing_mode in self.MODE_CONFIG
        self.missing_mode = missing_mode
        self.mode_cfg = self.MODE_CONFIG[missing_mode]
        self.audio_feat_dir = audio_feat_dir
        self.vision_feat_dir = vision_feat_dir
        # 默认仍生成描述+分数；新回归路线显式设为 False，使描述只作为
        # 辅助任务，连续情感监督由独立回归头承担。
        self.include_sentiment_in_answer = include_sentiment_in_answer
        self.external_descriptions = {}
        if external_description_path:
            with open(external_description_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            mapping = payload.get("mapping", payload)
            for sample_id, value in mapping.items():
                if isinstance(value, dict):
                    value = value.get("description", value.get("generated", ""))
                self.external_descriptions[str(sample_id)] = str(value).strip()
        self.debug_limit = 1

        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)

    def build_instruction(self):
        target = self.mode_cfg["target"]
        output_fields = []
        schema_lines = []
        if "text" in target:
            output_fields.append("[Utterance]")
            schema_lines.append("[Utterance]: <中文文本内容>")
        if "audio" in target:
            output_fields.append("[Audio Description]")
            schema_lines.append("[Audio Description]: <中文音频语义描述>")
        if "vision" in target:
            output_fields.append("[Visual Description]")
            schema_lines.append("[Visual Description]: <中文视觉语义描述>")
        if self.include_sentiment_in_answer:
            output_fields.append("[Sentiment Score]")
            schema_lines.append("[Sentiment Score]: <一个 -1.0 到 1.0 之间的一位小数>")

        if self.missing_mode == 0:
            core_task = "基于输入特征重建所有模态（文本、音频、视觉）的语义描述。"
        else:
            core_task = f"想象并生成缺失模态的语义描述：{', '.join(target)}。"

        instruction = (
            f"### Task: {core_task}\n"
            f"你必须严格按照下面的输出格式逐行生成，字段名必须完全一致：\n"
            f"{chr(10).join(schema_lines)}\n"
            f"只输出这些字段，并严格保持顺序：{', '.join(output_fields)}。\n"
            f"先生成需要的中文语义描述。\n"
            f"禁止输出解释、角色名、任务文本、英文前缀或额外字段。"
        )
        if self.include_sentiment_in_answer:
            instruction += (
                "\n最后一行必须是 [Sentiment Score]: 数值。"
                "数值必须是一位小数，范围是 -1.0 到 1.0。"
                "不要写 Sentiment Score:，不要写 [Sentiment Score] =，"
                "只能写 [Sentiment Score]:。"
            )
        return instruction

    def __getitem__(self, idx):
        sample = self.samples[idx]
        sample_id = sample["id"]
        text_content = sample["utterance"]
        audio_desc = sample["audio_description"]
        vision_desc = sample["video_description"]
        sentiment_score = sample["label"]["sentiment_score"]

        visible_modes = self.mode_cfg["visible"]
        target_modes = self.mode_cfg["target"]
        visible_parts = []
        target_parts = []

        if "text" in visible_modes:
            visible_parts.append(f"[Input Utterance]: {text_content}")
        if "text" in target_modes:
            target_parts.append(f"[Utterance]: {text_content}")

        if "audio" in visible_modes:
            visible_parts.append("[Audio Input]: <Feature Tensor Provided>")
        else:
            visible_parts.append("[Audio Input]: [Missing - Infer from available modalities]")
        if "audio" in target_modes:
            target_parts.append(f"[Audio Description]: {audio_desc}")

        if "vision" in visible_modes:
            visible_parts.append("[Visual Input]: <Feature Tensor Provided>")
        else:
            visible_parts.append("[Visual Input]: [Missing - Infer from available modalities]")
        if "vision" in target_modes:
            target_parts.append(f"[Visual Description]: {vision_desc}")

        # description_answer 永远不含真实标签，避免想象编码发生标签泄漏。
        gt_description_answer = "\n".join(target_parts)
        description_answer = gt_description_answer
        if self.external_descriptions:
            sample_key = str(sample_id)
            if sample_key not in self.external_descriptions:
                raise KeyError(f"外部想象描述缺少 sample_id={sample_key}")
            description_answer = (
                self.external_descriptions[sample_key]
                or "[No reliable missing-modality description]"
            )
            target_parts = [description_answer]

        if self.include_sentiment_in_answer:
            target_parts.append(f"[Sentiment Score]: {sentiment_score:.1f}")

        prompt = (
            f"### INSTRUCTION:\n{self.build_instruction()}\n\n"
            f"### INPUTS:\n" + "\n".join(visible_parts) + "\n\n"
            f"### OUTPUT:"
        )
        answer = "\n".join(target_parts)

        feat_name = f"{sample_id}.pt"
        audio_feature = torch.zeros(1, 1024)
        vision_feature = torch.zeros(1, 1024)

        if self.audio_feat_dir:
            audio_path = os.path.join(self.audio_feat_dir, feat_name)
            if os.path.exists(audio_path):
                audio_feature = torch.load(audio_path).mean(dim=0, keepdim=True).float()

        if self.vision_feat_dir:
            vision_path = os.path.join(self.vision_feat_dir, feat_name)
            if os.path.exists(vision_path):
                vision_feature = torch.load(vision_path).mean(dim=0, keepdim=True).float()

        if self.debug_limit != -1 and idx < self.debug_limit:
            print(f"\n--- DEBUG SIMS ID: {sample_id} ---")
            print(f"PROMPT:\n{prompt}")
            print(f"ANSWER:\n{answer}")

        return {
            "instruction_input": prompt,
            "answer": answer,
            "description_answer": description_answer,
            "gt_description_answer": gt_description_answer,
            "sample_id": sample_id,
            "missing_mode": self.missing_mode,
            "sentiment": float(sentiment_score),
            "audio_feature": audio_feature,
            "vision_feature": vision_feature,
        }

    def __len__(self):
        return len(self.samples)
