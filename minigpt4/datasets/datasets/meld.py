import json
import os
import random
import torch
from torch.utils.data import Dataset
from collections import defaultdict

class MELDImaginationDataset(Dataset):

    MODE_CONFIG = {
        0: dict(visible=["text", "audio", "vision"], target=["text", "audio", "vision"]),
        1: dict(visible=["audio", "vision"], target=["text"]),
        2: dict(visible=["text", "vision"], target=["audio"]),
        3: dict(visible=["text", "audio"], target=["vision"]),
        4: dict(visible=["vision"], target=["text", "audio"]),
        5: dict(visible=["audio"], target=["text", "vision"]),
        6: dict(visible=["text"], target=["audio", "vision"]),
    }

    emotion2id = {
        "neutral": 0,
        "joy": 1,
        "sad": 2,
        "angry": 3,
        "fear": 4,
        "disgusted": 5,
        "surprised": 6
    }

    def __init__(self, jsonl_path, missing_mode, audio_feat_dir=None, vision_feat_dir=None):

        assert missing_mode in self.MODE_CONFIG

        self.emotion_instruction_pool = [
            "Please determine which emotion label in the video represents: joy, sad, neutral, angry, fear, surprised,disgusted",
            # "Identify the displayed emotion in the video: is it happy, sad, neutral, angry, worried, or surprise?",
            # "Determine the emotional state shown in the video, choosing from happy, sad, neutral, angry, worried, or surprise.",
            # "Please ascertain the specific emotion portrayed in the video, whether it be happy, sad, neutral, angry, worried, or surprise.",
            # "Assess and label the emotion evident in the video: could it be happy, sad, neutral, angry, worried, surprise?",
        ]

        self.samples = []
        self.missing_mode = missing_mode
        self.mode_cfg = self.MODE_CONFIG[missing_mode]

        self.audio_feat_dir = audio_feat_dir
        self.vision_feat_dir = vision_feat_dir
        self.debug_limit = 3

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

        self.build_conv_index()


    def build_conv_index(self):
            self.conv_map = defaultdict(list)
            for s in self.samples:
                cid = s["conversation_id"]
                self.conv_map[cid].append(s)
            for cid in self.conv_map:
                self.conv_map[cid] = sorted(self.conv_map[cid], key=lambda x: x["turn_id"])

    def build_history(self, sample, max_turns=3):
        cid = sample["conversation_id"]
        tid = sample["turn_id"]
        conv = self.conv_map[cid]
        history = []
        for s in conv:
            if s["turn_id"] >= tid: break
            speaker = s.get("speaker", "Speaker")
            text = s["semantic"]["text"]
            # 只有 50% 概率提供历史情绪，防止过度依赖标签
            if random.random() > 0.5:
                emo = s["emotion"]["emotion_7"]
                history.append(f"{speaker} ({emo}): {text}")
            else:
                history.append(f"{speaker}: {text}")
        history = history[-max_turns:]
        return "\n".join(history) if history else "No prior context."


    def build_instruction(self):
            target = self.mode_cfg["target"]
            
            # 针对不同模式生成高度精准的指令
            if self.missing_mode == 0:
                core_task = "Reconstruct the descriptions for ALL modalities (Text, Audio, Vision) based on the input features."
            else:
                core_task = f"Imagine and generate the MISSING descriptions for: {', '.join(target)}."

            instr = (
                f"### Task: {core_task}\n"
                f" Finally, identify the speaker's emotion from: neutral, joy, sad, angry, fear, disgusted, surprised."
            )
            return instr

    def __getitem__(self, idx):
            s = self.samples[idx]
            sem = s["semantic"]
            is_debug = (self.debug_limit == -1) or (idx < self.debug_limit)

            visible_parts = []
            target_parts = []

            # 获取配置
            visible_modes = self.mode_cfg["visible"]
            target_modes = self.mode_cfg["target"]

            # --- 1. Text 处理 ---
            if "text" in visible_modes:
                # Mode 0 下即使 visible 包含 text，为了对齐特征，我们也只给内容不让它抄
                visible_parts.append(f"[Input Utterance]: {sem['text']}")
            if "text" in target_modes:
                target_parts.append(f"[Utterance]: {sem['text']}")

            # --- 2. Audio 处理 ---
            if self.missing_mode == 0:
                # Mode 0: 强迫特征对齐，输入端不给文字
                visible_parts.append("[Audio Input]: <Feature Tensor Provided>")
            else:
                if "audio" in visible_modes:
                    visible_parts.append(f"[Given Audio Description]: {sem['audio_desc']}")
                else:
                    visible_parts.append("[Audio Input]: [Missing - Infer from feature]")

            if "audio" in target_modes:
                target_parts.append(f"[Audio Description]: {sem['audio_desc']}")

            # --- 3. Vision 处理 ---
            if self.missing_mode == 0:
                visible_parts.append("[Visual Input]: <Feature Tensor Provided>")
            else:
                if "vision" in visible_modes:
                    visible_parts.append(f"[Given Visual Description]: {sem['vision_desc']}")
                else:
                    visible_parts.append("[Visual Input]: [Missing - Infer from feature]")

            if "vision" in target_modes:
                target_parts.append(f"[Visual Description]: {sem['vision_desc']}")

            # --- 4. Emotion 处理 (永远作为生成的最后一项) ---
            emotion_str = s["emotion"]["emotion_7"]
            target_parts.append(f"[Emotion]: {emotion_str}")

            # 组装
            visible_block = "\n".join(visible_parts)
            answer = "\n".join(target_parts)
            instruction = self.build_instruction()
            history_text = self.build_history(s)
            
            prompt = (
                f"### INSTRUCTION:\n{instruction}\n\n"
                f"### CONTEXT:\n{history_text}\n\n"
                f"### INPUTS:\n{visible_block}\n\n"
                f"### OUTPUT:"
            )

            # 特征加载
            conv_id = s["conversation_id"]
            utt_id = s["turn_id"]
            feat_name = f"dia{conv_id}utt{utt_id}.pt"
            audio_feature = torch.zeros(1, 1024)
            vision_feature = torch.zeros(1, 1024)

            if self.audio_feat_dir:
                audio_path = os.path.join(self.audio_feat_dir, feat_name)
                if os.path.exists(audio_path):
                    audio_feature = torch.load(audio_path).float()

            if self.vision_feat_dir:
                vision_path = os.path.join(self.vision_feat_dir, feat_name)
                if os.path.exists(vision_path):
                    vision_feature = torch.load(vision_path).float()

            if is_debug:
                print(f"\n{'-'*15} DEBUG MODE {self.missing_mode} {'-'*15}")
                print(f"PROMPT:\n{prompt}\n")
                print(f"ANSWER:\n{answer}\n")

            return {
                "instruction_input": prompt,
                "answer": answer,
                "sample_id": s.get("sample_id", f"{conv_id}_{utt_id}"),
                "emotion": self.emotion2id[emotion_str],
                "emotion_name": emotion_str,
                "missing_mode": self.missing_mode,
                "audio_feature": audio_feature,
                "vision_feature": vision_feature
        }

    def __len__(self):
        return len(self.samples)

