import json
import os

import torch
from torch.utils.data import Dataset


class SIMSDirectSentimentDataset(Dataset):
    MODE_CONFIG = {
        0: dict(visible=["text", "audio", "vision"]),
        1: dict(visible=["audio", "vision"]),
        2: dict(visible=["text", "vision"]),
        3: dict(visible=["text", "audio"]),
        4: dict(visible=["vision"]),
        5: dict(visible=["audio"]),
        6: dict(visible=["text"]),
    }

    def __init__(self, jsonl_path, missing_mode, audio_feat_dir=None, vision_feat_dir=None):
        assert missing_mode in self.MODE_CONFIG
        self.missing_mode = missing_mode
        self.mode_cfg = self.MODE_CONFIG[missing_mode]
        self.audio_feat_dir = audio_feat_dir
        self.vision_feat_dir = vision_feat_dir
        self.debug_limit = 1

        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)

    def build_instruction(self):
        visible = ", ".join(self.mode_cfg["visible"])
        return (
            f"### Task: 根据可见模态预测说话人的情感强度分数。可见模态：{visible}。\n"
            f"你必须严格按照下面格式输出一行，字段名必须完全一致：\n"
            f"[Sentiment Score]: <一个 -1.0 到 1.0 之间的一位小数>\n"
            f"只输出 [Sentiment Score]，不要生成音频描述、视觉描述、解释、角色名或任何额外字段。\n"
            f"不要写 Sentiment Score:，不要写 [Sentiment Score] =，不要输出方括号数字或单独数字。"
        )

    def __getitem__(self, idx):
        sample = self.samples[idx]
        sample_id = sample["id"]
        text_content = sample["utterance"]
        sentiment_score = sample["label"]["sentiment_score"]

        visible_modes = self.mode_cfg["visible"]
        visible_parts = []

        if "text" in visible_modes:
            visible_parts.append(f"[Input Utterance]: {text_content}")

        if "audio" in visible_modes:
            visible_parts.append("[Audio Input]: <Feature Tensor Provided>")
        else:
            visible_parts.append("[Audio Input]: [Missing]")

        if "vision" in visible_modes:
            visible_parts.append("[Visual Input]: <Feature Tensor Provided>")
        else:
            visible_parts.append("[Visual Input]: [Missing]")

        prompt = (
            f"### INSTRUCTION:\n{self.build_instruction()}\n\n"
            f"### INPUTS:\n" + "\n".join(visible_parts) + "\n\n"
            f"### OUTPUT:"
        )
        answer = f"[Sentiment Score]: {sentiment_score:.1f}"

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
            print(f"\n--- DEBUG SIMS DIRECT ID: {sample_id} ---")
            print(f"PROMPT:\n{prompt}")
            print(f"ANSWER:\n{answer}")

        return {
            "instruction_input": prompt,
            "answer": answer,
            "sample_id": sample_id,
            "missing_mode": self.missing_mode,
            "sentiment": float(sentiment_score),
            "audio_feature": audio_feature,
            "vision_feature": vision_feature,
        }

    def __len__(self):
        return len(self.samples)
