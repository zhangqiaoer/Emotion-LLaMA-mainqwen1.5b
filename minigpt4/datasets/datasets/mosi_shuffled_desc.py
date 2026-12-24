import json
import os

import torch
from torch.utils.data import Dataset


class MOSIShuffledDescriptionSentimentDataset(Dataset):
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
        shuffle_offset=1,
        shuffle_strategy="cross_video",
    ):
        assert missing_mode in self.MODE_CONFIG
        self.missing_mode = missing_mode
        self.mode_cfg = self.MODE_CONFIG[missing_mode]
        self.audio_feat_dir = audio_feat_dir
        self.vision_feat_dir = vision_feat_dir
        self.shuffle_offset = int(shuffle_offset)
        self.shuffle_strategy = shuffle_strategy
        self.debug_limit = 1

        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)

        if len(self.samples) < 2:
            raise ValueError("Shuffled-Desc requires at least two samples.")
        if self.shuffle_offset % len(self.samples) == 0:
            self.shuffle_offset = 1
        self.shuffled_indices = self._build_shuffled_indices()

    def _video_prefix(self, sample):
        return sample["id"].rsplit("_", 1)[0]

    def _build_shuffled_indices(self):
        n = len(self.samples)
        indices = []
        for idx, sample in enumerate(self.samples):
            if self.shuffle_strategy == "offset":
                indices.append((idx + self.shuffle_offset) % n)
                continue

            source_video = self._video_prefix(sample)
            candidate = (idx + self.shuffle_offset) % n
            searched = 0
            while searched < n and self._video_prefix(self.samples[candidate]) == source_video:
                candidate = (candidate + 1) % n
                searched += 1
            if candidate == idx:
                candidate = (idx + 1) % n
            indices.append(candidate)
        return indices

    def build_instruction(self):
        visible = ", ".join(self.mode_cfg["visible"])
        target = ", ".join(self.mode_cfg["target"])
        return (
            "### Task: Predict the speaker's sentiment score using the available modalities "
            f"({visible}) and the provided semantic perspective for the missing modality "
            f"({target}).\n"
            "Output only [Sentiment Score] as one decimal number from -3.0 to 3.0.\n"
            "Do not generate modality descriptions, explanations, role names, examples, or any extra fields."
        )

    def __getitem__(self, idx):
        sample = self.samples[idx]
        shuffled = self.samples[self.shuffled_indices[idx]]

        sample_id = sample["id"]
        text_content = sample["utterance"]
        sentiment_score = sample["label"]["sentiment_score"]

        shuffled_text = shuffled["utterance"]
        shuffled_audio_desc = shuffled["audio_description"]
        shuffled_vision_desc = shuffled["video_description"]

        visible_modes = self.mode_cfg["visible"]
        target_modes = self.mode_cfg["target"]
        visible_parts = []

        if "text" in visible_modes:
            visible_parts.append(f"[Input Utterance]: {text_content}")
        else:
            visible_parts.append("[Input Utterance]: [Missing]")

        if "audio" in visible_modes:
            visible_parts.append("[Audio Input]: <Feature Tensor Provided>")
        else:
            visible_parts.append("[Audio Input]: [Missing]")

        if "vision" in visible_modes:
            visible_parts.append("[Visual Input]: <Feature Tensor Provided>")
        else:
            visible_parts.append("[Visual Input]: [Missing]")

        if "text" in target_modes:
            visible_parts.append(f"[Shuffled Missing Utterance]: {shuffled_text}")
        if "audio" in target_modes:
            visible_parts.append(f"[Shuffled Missing Audio Description]: {shuffled_audio_desc}")
        if "vision" in target_modes:
            visible_parts.append(f"[Shuffled Missing Visual Description]: {shuffled_vision_desc}")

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
            print(f"\n--- DEBUG MOSI SHUFFLED-DESC ID: {sample_id} ---")
            print(f"SHUFFLED SOURCE ID: {shuffled['id']}")
            print(f"PROMPT:\n{prompt}")
            print(f"ANSWER:\n{answer}")

        return {
            "instruction_input": prompt,
            "answer": answer,
            "sample_id": sample_id,
            "shuffled_sample_id": shuffled["id"],
            "missing_mode": self.missing_mode,
            "sentiment": float(sentiment_score),
            "audio_feature": audio_feature,
            "vision_feature": vision_feature,
        }

    def __len__(self):
        return len(self.samples)
