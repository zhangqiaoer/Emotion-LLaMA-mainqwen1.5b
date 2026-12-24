import json
import os

import torch
from torch.utils.data import Dataset


class SIMSAffectivePilotDataset(Dataset):
    MODE_CONFIG = {
        0: dict(visible=["text", "audio", "vision"], target=["text", "audio", "vision"]),
        1: dict(visible=["audio", "vision"], target=["text"]),
        2: dict(visible=["text", "vision"], target=["audio"]),
        3: dict(visible=["text", "audio"], target=["vision"]),
        4: dict(visible=["vision"], target=["text", "audio"]),
        5: dict(visible=["audio"], target=["text", "vision"]),
        6: dict(visible=["text"], target=["audio", "vision"]),
    }

    def __init__(self, jsonl_path, missing_mode, audio_feat_dir=None, vision_feat_dir=None):
        assert missing_mode in self.MODE_CONFIG
        self.missing_mode = missing_mode
        self.mode_cfg = self.MODE_CONFIG[missing_mode]
        self.audio_feat_dir = audio_feat_dir
        self.vision_feat_dir = vision_feat_dir
        self.debug_limit = 1

        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

    def build_instruction(self):
        target = self.mode_cfg["target"]
        output_fields = []
        schema_lines = []
        if "text" in target:
            output_fields.append("[Utterance]")
            schema_lines.append("[Utterance]: <中文文本内容>")
        if "audio" in target:
            output_fields.append("[Audio Affective Description]")
            schema_lines.append("[Audio Affective Description]: <中文音频情感语义描述>")
        if "vision" in target:
            output_fields.append("[Visual Affective Description]")
            schema_lines.append("[Visual Affective Description]: <中文视觉情感语义描述>")
        output_fields.append("[Sentiment Evidence]")
        output_fields.append("[Sentiment Score]")
        schema_lines.append("[Sentiment Evidence]: <支持情感判断的中文证据>")
        schema_lines.append("[Sentiment Score]: <一个 -1.0 到 1.0 之间的一位小数>")

        if self.missing_mode == 0:
            core_task = "基于输入特征生成所有模态的情感语义描述。"
        else:
            core_task = f"想象并生成缺失模态的情感语义描述：{', '.join(target)}。"

        return (
            f"### Task: {core_task}\n"
            f"请重点关注语气、态度、调侃、抗拒、紧张、压抑、兴奋、亲切、讽刺、无奈等情感线索。\n"
            f"不要只重复音高、语速、音量、眉头下压、嘴部张开等低层特征。\n"
            f"你必须严格按照下面的输出格式逐行生成，字段名必须完全一致：\n"
            f"{chr(10).join(schema_lines)}\n"
            f"只输出这些字段，并严格保持顺序：{', '.join(output_fields)}。\n"
            f"最后一行必须是 [Sentiment Score]: 数值。\n"
            f"数值必须是一位小数，范围是 -1.0 到 1.0。"
        )

    def __getitem__(self, idx):
        sample = self.samples[idx]
        sample_id = sample["id"]
        text_content = sample["utterance"]
        audio_desc = sample["audio_affective_description"]
        vision_desc = sample["video_affective_description"]
        evidence = sample["sentiment_evidence"]
        sentiment_score = float(sample["sentiment_score"])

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
            target_parts.append(f"[Audio Affective Description]: {audio_desc}")

        if "vision" in visible_modes:
            visible_parts.append("[Visual Input]: <Feature Tensor Provided>")
        else:
            visible_parts.append("[Visual Input]: [Missing - Infer from available modalities]")
        if "vision" in target_modes:
            target_parts.append(f"[Visual Affective Description]: {vision_desc}")

        target_parts.append(f"[Sentiment Evidence]: {evidence}")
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
            print(f"\n--- DEBUG SIMS AFFECTIVE PILOT ID: {sample_id} ---")
            print(f"PROMPT:\n{prompt}")
            print(f"ANSWER:\n{answer}")

        return {
            "instruction_input": prompt,
            "answer": answer,
            "sample_id": sample_id,
            "missing_mode": self.missing_mode,
            "sentiment": sentiment_score,
            "audio_feature": audio_feature,
            "vision_feature": vision_feature,
        }

    def __len__(self):
        return len(self.samples)
