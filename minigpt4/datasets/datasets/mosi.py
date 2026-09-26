import json
import os
import random
import torch
from torch.utils.data import Dataset
from torch.utils.data.dataloader import default_collate
from torch.nn.utils.rnn import pad_sequence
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
        text_description_path=None,
        use_dynamic_spi_prompt=False,
        preserve_temporal_features=False,
        use_aligned_observed_evidence_prompt=False,
        prompt_ablation_variant="legacy_append",
        generation_target_type=None,
        text_description_field="Text Description",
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
        self.text_description_field = str(text_description_field).strip()
        if self.text_description_field not in {"Text Description", "Semantic Description"}:
            raise ValueError(
                f"Unsupported text_description_field={self.text_description_field}"
            )
        # 文本缺失时不再把原台词当作“想象”目标，而是读取仅由
        # transcript 标注的文本特异性情感语义，避免把任务退化为逐字转写。
        self.text_descriptions = {}
        if text_description_path:
            with open(text_description_path, "r", encoding="utf-8") as stream:
                raw = stream.read().strip()
            if raw:
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    # JSONL 的首行同样以“{”开头，不能根据首字符
                    # 判断格式；整文件解析失败后再逐行解析。
                    payload = None
                if payload is not None:
                    if isinstance(payload, dict):
                        payload = payload.get("mapping", payload)
                        rows = [
                            {"sample_id": key, **(value if isinstance(value, dict) else {"text_description": value})}
                            for key, value in payload.items()
                        ]
                    else:
                        rows = payload
                else:
                    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
                for row in rows:
                    sample_id = str(row.get("sample_id", row.get("id", ""))).strip()
                    description = str(row.get("text_description", "")).strip()
                    if sample_id and description:
                        self.text_descriptions[sample_id] = description
        # 旧实验默认仍生成描述和分数；gated V2 会关闭该选项，
        # 让语言模型只学习描述，情感分数交给独立回归头。
        self.include_sentiment_in_answer = include_sentiment_in_answer
        # 三路线对照使用显式 Target 类型；None 时严格兼容历史布尔开关。
        if generation_target_type is None:
            generation_target_type = (
                "description_score"
                if include_sentiment_in_answer
                else "description_only"
            )
        self.generation_target_type = str(generation_target_type)
        if self.generation_target_type not in {
            "description_only",
            "score_only",
            "description_score",
        }:
            raise ValueError(
                f"Unsupported generation_target_type={self.generation_target_type}"
            )
        self.include_sentiment_in_answer = self.generation_target_type in {
            "score_only", "description_score"
        }
        # 新 SPI-SFT 路线使用按缺失状态定制的任务说明。默认关闭，保证
        # 历史 checkpoint 的 prompt 与监督文本完全不变。
        self.use_dynamic_spi_prompt = bool(use_dynamic_spi_prompt)
        # 默认保留历史的 utterance-level 均值特征；只有 TemporalResampler
        # 实验显式开启后才返回完整时序，避免旧 checkpoint 输入协议漂移。
        self.preserve_temporal_features = bool(preserve_temporal_features)
        # 实验性对齐 Prompt：只在文本可见且仅缺音频/视觉的 m2、m3 中启用。
        # 连续特征和缺失 token 通过显式占位符插入对应语义区域；默认关闭，
        # 保证所有历史实验的输入序列完全不变。
        self.use_aligned_observed_evidence_prompt = bool(
            use_aligned_observed_evidence_prompt
        )
        # Prompt 单变量消融。legacy_append 完全复现旧路径；其余两种中间态
        # 只用于 m3，依次改变 token 位置、再加入已观测音频描述。
        self.prompt_ablation_variant = str(prompt_ablation_variant)
        if self.use_aligned_observed_evidence_prompt:
            self.prompt_ablation_variant = "full_aligned"
        valid_prompt_variants = {
            "legacy_append",
            "placeholder_only",
            "placeholder_with_description",
            "full_aligned",
        }
        if self.prompt_ablation_variant not in valid_prompt_variants:
            raise ValueError(
                f"Unsupported prompt_ablation_variant={self.prompt_ablation_variant}"
            )
        if self.prompt_ablation_variant != "legacy_append" and self.missing_mode not in (2, 3):
            raise ValueError(
                "Prompt ablation variants only support m2/m3"
            )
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
            if self.generation_target_type != "score_only" and "text" in target:
                output_fields.append(f"[{self.text_description_field}]")
            if self.generation_target_type != "score_only" and "audio" in target:
                output_fields.append("[Audio Description]")
            if self.generation_target_type != "score_only" and "vision" in target:
                output_fields.append("[Visual Description]")
            if self.generation_target_type in {"score_only", "description_score"}:
                output_fields.append("[Sentiment Score]")

            # 新路线严格沿用仓库既有模式编号：m4=仅视觉可见，m5=仅音频可见。
            # 指令只要求恢复任务相关语义，不声称重建原始声学或视觉信号。
            dynamic_tasks = {
                0: (
                    "Describe the utterance semantics, vocal affect, and facial "
                    "affect conveyed by all observed modalities."
                ),
                1: (
                    "Infer the missing utterance-level semantic intent and its "
                    "affective implication from the observed vocal tone and facial expressions."
                ),
                2: (
                    "Infer the missing vocal tone and acoustic affect from the "
                    "observed transcript and facial expressions."
                ),
                3: (
                    "Infer the missing facial expressions and visual affect from "
                    "the observed transcript and vocal tone."
                ),
                4: (
                    "Infer the missing utterance-level semantic intent and vocal "
                    "affect using only the observed facial expressions."
                ),
                5: (
                    "Infer the missing utterance-level semantic intent and facial "
                    "affect using only the observed vocal tone."
                ),
                6: (
                    "Infer the missing vocal affect and facial expressions using "
                    "only the observed transcript."
                ),
            }
            if self.generation_target_type == "score_only":
                core_task = (
                    "Predict the continuous sentiment score directly from the "
                    "observed modalities under the specified missing state."
                )
            elif self.use_dynamic_spi_prompt:
                core_task = dynamic_tasks[self.missing_mode]
            elif self.missing_mode == 0:
                core_task = "Reconstruct the descriptions for ALL modalities (Text, Audio, Vision) based on the input features."
            else:
                core_task = f"Imagine and generate the MISSING descriptions for: {', '.join(target)}."

            missing_modes = [
                name.title()
                for name in ("text", "audio", "vision")
                if name not in self.mode_cfg["visible"]
            ]
            status_line = ""
            if self.use_dynamic_spi_prompt:
                missing_text = ", ".join(missing_modes) if missing_modes else "None"
                status_line = f"Missing Modalities: {missing_text}\n"

            instr_parts = [
                f"{status_line}### Task: {core_task}\n"
                f"Output only these fields in this exact order: {', '.join(output_fields)}.\n"
                f"Do not output explanations, role names, task text, examples, or any extra fields.\n"
                f"Generate the requested semantic descriptions."
            ]
            if self.generation_target_type in {"score_only", "description_score"}:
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
            text_desc = self.text_descriptions.get(str(v_id), "")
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
                if not text_desc:
                    raise KeyError(
                        f"文本缺失模式 m{self.missing_mode} 缺少 sample_id={v_id} "
                        "的 text_description；禁止回退到原始台词"
                    )
                target_parts.append(f"[{self.text_description_field}]: {text_desc}")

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
            if self.generation_target_type == "score_only":
                target_parts = []
            if self.generation_target_type in {"score_only", "description_score"}:
                target_parts.append(f"[Sentiment Score]: {sentiment_score:.1f}")

            # 组装。对齐实验只输入已观测模态的描述；缺失模态描述严格作为 Target。
            answer = "\n".join(target_parts)
            if self.prompt_ablation_variant == "full_aligned":
                if self.missing_mode == 2:
                    observed = "Text, Vision"
                    missing = "Audio"
                    evidence = (
                        f"<Observed Text>\n{text_content}\n</Observed Text>\n\n"
                        "<Observed Visual Feature>\n"
                        "<VisionFeatureHere>\n"
                        "</Observed Visual Feature>\n\n"
                        f"<Observed Visual Description>\n{vision_desc}\n"
                        "</Observed Visual Description>\n\n"
                        "<Missing Audio>\n"
                        "<AudioMissingHere>\n"
                        "</Missing Audio>"
                    )
                    task_text = (
                        "Infer the task-relevant vocal affect that the unavailable "
                        "audio would most likely contribute to sentiment prediction."
                    )
                    output_field = "[Audio Description]"
                else:
                    observed = "Text, Audio"
                    missing = "Vision"
                    evidence = (
                        f"<Observed Text>\n{text_content}\n</Observed Text>\n\n"
                        "<Observed Audio Feature>\n"
                        "<AudioFeatureHere>\n"
                        "</Observed Audio Feature>\n\n"
                        f"<Observed Audio Description>\n{audio_desc}\n"
                        "</Observed Audio Description>\n\n"
                        "<Missing Vision>\n"
                        "<VisionMissingHere>\n"
                        "</Missing Vision>"
                    )
                    task_text = (
                        "Infer the task-relevant facial expressions and visual affect "
                        "that the unavailable vision would most likely contribute to "
                        "sentiment prediction."
                    )
                    output_field = "[Visual Description]"

                prompt = (
                    "### MODALITY STATUS\n"
                    f"Observed Modalities: {observed}\n"
                    f"Missing Modalities: {missing}\n\n"
                    "### OBSERVED EVIDENCE\n"
                    f"{evidence}\n\n"
                    "### TASK\n"
                    f"{task_text}\n\n"
                    "### OUTPUT REQUIREMENT\n"
                    "Generate semantic descriptions only for the missing modality.\n"
                    f"Output only this field: {output_field}.\n"
                    "Do not output explanations, sentiment scores, or extra fields.\n\n"
                    "### OUTPUT:"
                )
            elif self.prompt_ablation_variant in {
                "placeholder_only",
                "placeholder_with_description",
            }:
                # 保持旧版 instruction、字段名与 System Prompt 不变，只把
                # m3 的音频特征和视觉缺失 token 插回各自占位符位置。
                if self.missing_mode != 3:
                    raise ValueError(
                        "Controlled placeholder ablation currently targets m3 only"
                    )
                controlled_parts = [f"[Input Utterance]: {text_content}"]
                controlled_parts.append("[Audio Input]: <AudioFeatureHere>")
                if self.prompt_ablation_variant == "placeholder_with_description":
                    controlled_parts.append(
                        f"[Observed Audio Description]: {audio_desc}"
                    )
                controlled_parts.append("[Visual Input]: <VisionMissingHere>")
                instruction = self.build_instruction()
                controlled_block = "\n".join(controlled_parts)
                prompt = (
                    f"### INSTRUCTION:\n{instruction}\n\n"
                    f"### INPUTS:\n{controlled_block}\n\n"
                    f"### OUTPUT:"
                )
            else:
                visible_block = "\n".join(visible_parts)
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
                    # 保留完整时序，由模型中的 TemporalResampler 学习压缩为
                    # 固定数量的 soft tokens；不再在数据层做全局均值池化。
                    audio_feature = torch.load(
                        audio_path, map_location='cpu'
                    ).float()
                    if not self.preserve_temporal_features:
                        audio_feature = audio_feature.mean(dim=0, keepdim=True)

            if self.vision_feat_dir:
                vision_path = os.path.join(self.vision_feat_dir, feat_name)
                if os.path.exists(vision_path):
                    vision_feature = torch.load(
                        vision_path, map_location='cpu'
                    ).float()
                    if not self.preserve_temporal_features:
                        vision_feature = vision_feature.mean(dim=0, keepdim=True)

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
                # 三步轨迹 cold-start 只在训练期间把完整样本的语义标注当作
                # privileged supervision；推理 prompt 不会读取这些字段。
                "raw_utterance": text_content,
                "text_description": text_desc,
                "audio_description": audio_desc,
                "vision_description": vision_desc,
                "sample_id": v_id,
                "missing_mode": self.missing_mode,
                "sentiment": float(sentiment_score),
                "audio_feature": audio_feature,
                "vision_feature": vision_feature
            }

    def __len__(self):
        return len(self.samples)

    def collater(self, samples):
        """对变长音视频特征补齐，并返回可供 Cross-Attention 使用的 mask。"""
        if not samples:
            return {}

        audio_features = [sample["audio_feature"] for sample in samples]
        vision_features = [sample["vision_feature"] for sample in samples]
        audio_lengths = torch.tensor(
            [feature.shape[0] for feature in audio_features], dtype=torch.long
        )
        vision_lengths = torch.tensor(
            [feature.shape[0] for feature in vision_features], dtype=torch.long
        )
        audio_feature = pad_sequence(
            audio_features, batch_first=True, padding_value=0.0
        )
        vision_feature = pad_sequence(
            vision_features, batch_first=True, padding_value=0.0
        )
        audio_positions = torch.arange(audio_feature.shape[1]).unsqueeze(0)
        vision_positions = torch.arange(vision_feature.shape[1]).unsqueeze(0)

        shared = default_collate(
            [
                {
                    key: value
                    for key, value in sample.items()
                    if key not in {"audio_feature", "vision_feature"}
                }
                for sample in samples
            ]
        )
        shared.update(
            {
                "audio_feature": audio_feature,
                "vision_feature": vision_feature,
                "audio_attn_mask": audio_positions < audio_lengths.unsqueeze(1),
                "vision_attn_mask": vision_positions < vision_lengths.unsqueeze(1),
            }
        )
        return shared
