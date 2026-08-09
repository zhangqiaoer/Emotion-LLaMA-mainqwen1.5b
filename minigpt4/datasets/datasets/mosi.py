import json
import os
import random
import torch
from torch.utils.data import Dataset
from collections import defaultdict

class MOSIImaginationDataset(Dataset):

    MODE_CONFIG = {
        0: dict(visible=["text", "audio", "vision"], target=["text", "audio", "vision"]),
        1: dict(visible=["audio", "vision"], target=["text"]),
        2: dict(visible=["text", "vision"], target=["audio"]),
        3: dict(visible=["text", "audio"], target=["vision"]),
        4: dict(visible=["vision"], target=["text", "audio"]),
        5: dict(visible=["audio"], target=["text", "vision"]),
        6: dict(visible=["text"], target=["audio", "vision"]),
    }

    # emotion2id = {
    #     "neutral": 0,
    #     "joy": 1,
    #     "sad": 2,
    #     "angry": 3,
    #     "fear": 4,
    #     "disgusted": 5,
    #     "surprised": 6
    # }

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

        # self.emotion_instruction_pool = [
        #     "Please determine which emotion label in the video represents: joy, sad, neutral, angry, fear, surprised,disgusted",
        #     # "Identify the displayed emotion in the video: is it happy, sad, neutral, angry, worried, or surprise?",
        #     # "Determine the emotional state shown in the video, choosing from happy, sad, neutral, angry, worried, or surprise.",
        #     # "Please ascertain the specific emotion portrayed in the video, whether it be happy, sad, neutral, angry, worried, or surprise.",
        #     # "Assess and label the emotion evident in the video: could it be happy, sad, neutral, angry, worried, surprise?",
        # ]

        self.samples = []
        self.missing_mode = missing_mode
        self.mode_cfg = self.MODE_CONFIG[missing_mode]

        self.audio_feat_dir = audio_feat_dir
        self.vision_feat_dir = vision_feat_dir
        # 旧实验默认仍生成描述和分数；gated V2 会关闭该选项，
        # 让语言模型只学习描述，情感分数交给独立回归头。
        self.include_sentiment_in_answer = include_sentiment_in_answer
        # 双 checkpoint 阶段离线保存 TGRF 的想象描述。训练 Direct+Residual
        # 时按 sample_id 读取这些描述，避免同时把两套 1.5B 模型放入显存。
        self.external_descriptions = {}
        if external_description_path:
            with open(external_description_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            mapping = payload.get("mapping", payload)
            for sample_id, value in mapping.items():
                if isinstance(value, dict):
                    value = value.get("description", value.get("generated", ""))
                self.external_descriptions[str(sample_id)] = str(value).strip()
        self.debug_limit = 1

        # 加载标准 JSON 列表
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)



    def build_instruction(self):
            target = self.mode_cfg["target"]

            output_fields = []
            if "text" in target:
                output_fields.append("[Utterance]")
            if "audio" in target:
                output_fields.append("[Audio Description]")
            if "vision" in target:
                output_fields.append("[Visual Description]")
            if self.include_sentiment_in_answer:
                output_fields.append("[Sentiment Score]")

            # 针对不同模式生成高度精准的指令
            if self.missing_mode == 0:
                core_task = "Reconstruct the descriptions for ALL modalities (Text, Audio, Vision) based on the input features."
            else:
                core_task = f"Imagine and generate the MISSING descriptions for: {', '.join(target)}."

            instr_parts = [
                f"### Task: {core_task}\n"
                f"Output only these fields in this exact order: {', '.join(output_fields)}.\n"
                f"Do not output explanations, role names, task text, examples, or any extra fields.\n"
                f"Generate the requested semantic descriptions."
            ]
            if self.include_sentiment_in_answer:
                instr_parts.append(
                    "\nThen output [Sentiment Score] as the final line, "
                    "using one decimal number from -3.0 to 3.0."
                )
            return "".join(instr_parts)


    def __getitem__(self, idx):
            s = self.samples[idx]

            # --- 匹配你的 JSON 键名 ---
            v_id = s["id"]
            text_content = s["utterance"]
            audio_desc = s["audio_description"]
            vision_desc = s["video_description"]
            # 嵌套获取 sentiment_score
            sentiment_score = s["label"]["sentiment_score"]

            is_debug = (self.debug_limit != -1) and (idx < self.debug_limit)

            visible_parts = []
            target_parts = []
            visible_modes = self.mode_cfg["visible"]
            target_modes = self.mode_cfg["target"]

            # 1. Text
            if "text" in visible_modes:
                visible_parts.append(f"[Input Utterance]: {text_content}")
            if "text" in target_modes:
                target_parts.append(f"[Utterance]: {text_content}")

            # 2. Audio
            if "audio" in visible_modes:
                visible_parts.append("[Audio Input]: <Feature Tensor Provided>")
            else:
                visible_parts.append("[Audio Input]: [Missing - Infer from available modalities]")
            if "audio" in target_modes:
                target_parts.append(f"[Audio Description]: {audio_desc}")

            # 3. Vision
            if "vision" in visible_modes:
                visible_parts.append("[Visual Input]: <Feature Tensor Provided>")
            else:
                visible_parts.append("[Visual Input]: [Missing - Infer from available modalities]")
            if "vision" in target_modes:
                target_parts.append(f"[Visual Description]: {vision_desc}")

            # description_answer 永远不包含真实情感分数，供 gated 分支构造
            # 无标签泄漏的 imagination representation。
            gt_description_answer = "\n".join(target_parts)
            description_answer = gt_description_answer
            if self.external_descriptions:
                # 外部描述必须覆盖 answer 和 description_answer，保证训练时
                # imagination mask 对应的正是 TGRF 生成内容，而不是 GT 描述。
                sample_key = str(v_id)
                if sample_key not in self.external_descriptions:
                    raise KeyError(f"外部想象描述缺少 sample_id={sample_key}")
                description_answer = (
                    self.external_descriptions[sample_key]
                    or "[No reliable missing-modality description]"
                )
                target_parts = [description_answer]

            # 旧 SPI/TGRF 保留描述+分数生成；新 gated 配置只生成描述。
            if self.include_sentiment_in_answer:
                target_parts.append(f"[Sentiment Score]: {sentiment_score:.1f}")

            # 组装
            visible_block = "\n".join(visible_parts)
            answer = "\n".join(target_parts)
            instruction = self.build_instruction()

            prompt = (
                f"### INSTRUCTION:\n{instruction}\n\n"
                f"### INPUTS:\n{visible_block}\n\n"
                f"### OUTPUT:"
            )

            # --- 特征加载逻辑 ---
            feat_name = f"{v_id}.pt"
            audio_feature = torch.zeros(1, 1024)
            vision_feature = torch.zeros(1, 1024)

            if self.audio_feat_dir:
                audio_path = os.path.join(self.audio_feat_dir, feat_name)
                if os.path.exists(audio_path):
                    #audio_feature = torch.load(audio_path, map_location='cpu').float()
                    audio_feature = torch.load(audio_path).mean(dim=0, keepdim=True).float() # [N, 1024] -> [1, 1024]

            if self.vision_feat_dir:
                vision_path = os.path.join(self.vision_feat_dir, feat_name)
                if os.path.exists(vision_path):
                    #vision_feature = torch.load(vision_path, map_location='cpu').float()
                    vision_feature = torch.load(vision_path).mean(dim=0, keepdim=True).float() # [M, 1024] -> [1, 1024]

            if is_debug:
                print(f"\n--- DEBUG MOSI ID: {v_id} ---")
                print(f"PROMPT:\n{prompt}")
                print(f"ANSWER:\n{answer}")

            return {
                "instruction_input": prompt,
                "answer": answer,
                "description_answer": description_answer,
                # 外部描述训练时仍保留人工描述作为生成质量参考，避免把
                # TGRF 输入同时当成预测与 GT，导致 BLEU/ROUGE 虚高。
                "gt_description_answer": gt_description_answer,
                "sample_id": v_id,
                "missing_mode": self.missing_mode,
                "sentiment": float(sentiment_score),
                "audio_feature": audio_feature,
                "vision_feature": vision_feature
            }

    def __len__(self):
        return len(self.samples)
