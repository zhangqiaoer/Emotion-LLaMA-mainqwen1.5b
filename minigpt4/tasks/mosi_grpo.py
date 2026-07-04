import re

import torch

from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_pretrain import MOSIPretrainTask


@registry.register_task("mosi_grpo")
class MOSIGRPOTask(MOSIPretrainTask):
    """
    GRPO-style optimization branch for MOSI.

    This task reuses MOSIPretrainTask's dataloading, validation and metrics, but
    replaces the supervised train step with grouped reward optimization.
    """

    @classmethod
    def setup_task(cls, cfg):
        task = cls()
        run_cfg = cfg.run_cfg
        task.grpo_num_generations = int(run_cfg.get("grpo_num_generations", 4))
        task.grpo_max_new_tokens = int(run_cfg.get("grpo_max_new_tokens", 160))
        task.grpo_temperature = float(run_cfg.get("grpo_temperature", 0.9))
        task.grpo_top_p = float(run_cfg.get("grpo_top_p", 0.95))
        task.grpo_reward_scale = float(run_cfg.get("grpo_reward_scale", 1.0))
        task.grpo_sft_coef = float(run_cfg.get("grpo_sft_coef", 0.05))
        task.grpo_format_bonus = float(run_cfg.get("grpo_format_bonus", 0.1))
        task.grpo_length_bonus = float(run_cfg.get("grpo_length_bonus", 0.02))
        task.grpo_similarity_scale = float(run_cfg.get("grpo_similarity_scale", 0.2))
        task.grpo_similarity_min_tokens = int(run_cfg.get("grpo_similarity_min_tokens", 3))
        task.grpo_use_sentiment_reward = bool(run_cfg.get("grpo_use_sentiment_reward", True))
        task.grpo_use_format_reward = bool(run_cfg.get("grpo_use_format_reward", True))
        task.grpo_use_length_reward = bool(run_cfg.get("grpo_use_length_reward", True))
        task.grpo_use_similarity_reward = bool(run_cfg.get("grpo_use_similarity_reward", True))
        return task

    def train_step(self, model, samples):
        generated_groups = []
        with torch.no_grad():
            for _ in range(self.grpo_num_generations):# 循环生成 N 次回答（默认4次）
                generated_groups.append(
                    model.generate_from_samples(
                        samples,# 输入的样本
                        max_new_tokens=self.grpo_max_new_tokens,# 最大长度
                        num_beams=1,# 不使用束搜索
                        do_sample=True,# 随机采样
                        top_p=self.grpo_top_p,# 随机性控制
                        temperature=self.grpo_temperature,
                    )
                )
        self._switch_model_for_training(model)# 切换模型到训练模式

        batch_size = len(samples["answer"])# 拿到样本数量
        repeated_samples = self._repeat_samples(samples, self.grpo_num_generations)# 把原始样本复制 N 份（因为生成了N个回答）
        repeated_samples["answer"] = [# 把4轮生成的回答铺平，放进样本里
            generated_groups[group_idx][sample_idx]
            for sample_idx in range(batch_size)
            for group_idx in range(self.grpo_num_generations)
        ]

        nll_loss = model(repeated_samples, reduction="none")["loss"]# 计算负对数似然损失（语言模型基础损失）

        # ---- Old reward (kept for easy comparison) ----
        # rewards = self._build_grpo_rewards(generated_groups, samples["sentiment"]) # 给每个生成的回答计算奖励
        # advantages = self._normalize_group_rewards(rewards).reshape(-1).to(nll_loss.device)# 对奖励做标准化
        # # Minimize NLL for above-average samples and maximize it for below-average samples.
        # rl_loss = (nll_loss * advantages.detach()).mean() # 强化学习核心：奖励高的减少loss，奖励低的增加loss

        # ---- New composite reward ----
        rewards = self._build_composite_rewards(generated_groups, samples) # 给每个生成的回答计算组合奖励
        advantages = self._normalize_group_rewards(rewards).reshape(-1).to(nll_loss.device)# 对奖励做标准化
        # Positive advantage lowers NLL for better samples, negative advantage raises it.
        rl_loss = (nll_loss * advantages.detach()).mean() # 强化学习核心：奖励高的减少loss，奖励低的增加loss
        

        if self.grpo_sft_coef > 0:
            sft_loss = model(samples)["loss"]
            return rl_loss + self.grpo_sft_coef * sft_loss# 如果开启了监督学习，就加一个监督loss
        return rl_loss

    def _switch_model_for_training(self, model):
        try: # 如果是 unsloth 模型，开启训练模式
            from unsloth import FastLanguageModel

            FastLanguageModel.for_training(model.llama_model)
        except Exception:
            pass
        model.train() # 通用：切换到训练模式

    def _repeat_samples(self, samples, repeats):
        repeated = {}
        for key, value in samples.items(): # 遍历样本里的所有数据
            if torch.is_tensor(value):# 张量复制多次
                repeated[key] = value.repeat_interleave(repeats, dim=0)
            elif isinstance(value, list):# 列表复制多次
                repeated[key] = [item for item in value for _ in range(repeats)]
            else:
                repeated[key] = value
        return repeated

    def _extract_target_fields(self, answer_text):
        fields = {}
        current_key = None
        buffer = []

        def flush():
            nonlocal current_key, buffer
            if current_key is not None:
                fields[current_key] = "\n".join(buffer).strip()
            current_key = None
            buffer = []

        for raw_line in answer_text.splitlines():
            line = raw_line.strip()
            if line.startswith("[Sentiment Score]:"):
                flush()
                fields["sentiment"] = line.split(":", 1)[1].strip()
            elif line.startswith("[Audio Description]:"):
                flush()
                current_key = "audio"
                buffer = [line.split(":", 1)[1].strip()]
            elif line.startswith("[Visual Description]:"):
                flush()
                current_key = "visual"
                buffer = [line.split(":", 1)[1].strip()]
            elif line.startswith("[Utterance]:"):
                flush()
                current_key = "text"
                buffer = [line.split(":", 1)[1].strip()]
            elif current_key is not None:
                buffer.append(line)

        flush()
        return fields

    def _build_grpo_rewards(self, generated_groups, sentiments):
        if torch.is_tensor(sentiments): # 把标签转成列表
            labels = sentiments.detach().float().cpu().tolist()
        else:
            labels = [float(x) for x in sentiments]

        rows = []
        for sample_idx, label in enumerate(labels):# 遍历每个样本
            rewards = []
            for group_idx in range(self.grpo_num_generations):# 遍历该样本的每一次生成
                text = generated_groups[group_idx][sample_idx]# 拿到生成的文本
                pred_score = self._extract_sentiment_score(text) # 提取情感分数
                if pred_score is None:# 提取不到 → 惩罚
                    reward = -3.0
                else:# 分数越接近label，奖励越高  #-abs(...) = 差距越大，结果越小（甚至负数）
                    reward = -abs(pred_score - label) * self.grpo_reward_scale
                    if "[Sentiment Score]" in text:# 格式正确，额外奖励
                        reward += self.grpo_format_bonus
                rewards.append(reward)
            rows.append(rewards)
        return torch.tensor(rows, dtype=torch.float32)# 返回奖励矩阵

    def _build_composite_rewards(self, generated_groups, samples):
        if torch.is_tensor(samples["sentiment"]):
            labels = samples["sentiment"].detach().float().cpu().tolist()
        else:
            labels = [float(x) for x in samples["sentiment"]]

        missing_modes = samples.get("missing_mode", 6)
        if torch.is_tensor(missing_modes):
            missing_modes = missing_modes.detach().cpu().tolist()
        if not isinstance(missing_modes, list):
            missing_modes = [missing_modes] * len(labels)

        gt_answers = samples["answer"]
        rows = []
        for sample_idx, label in enumerate(labels):
            gt_fields = self._extract_target_fields(gt_answers[sample_idx])
            target_keys = self._missing_mode_to_target_keys(int(missing_modes[sample_idx]))
            rewards = []
            for group_idx in range(self.grpo_num_generations):
                text = generated_groups[group_idx][sample_idx]
                gen_fields = self._extract_target_fields(text)

                # 1) Sentiment reward: closer predicted score gets higher reward.
                reward = 0.0
                if self.grpo_use_sentiment_reward:
                    pred_score = self._extract_sentiment_score(text)
                    if pred_score is None:
                        reward = -3.0
                    else:
                        reward = -abs(pred_score - label) * self.grpo_reward_scale

                # 2) Format reward: require the final score field.
                if self.grpo_use_format_reward and "[Sentiment Score]" in text:
                    reward += self.grpo_format_bonus

                # 3) Length reward: discourage empty output and very long rambling output.
                if self.grpo_use_length_reward:
                    token_count = self._generation_length(text)
                    if 5 <= token_count <= 220:
                        reward += self.grpo_length_bonus
                    else:
                        reward -= self.grpo_length_bonus

                # 4) Description similarity reward: compare generated target descriptions with GT.
                if self.grpo_use_similarity_reward:
                    sim_reward = 0.0
                    for key in target_keys:
                        if key in gt_fields and key in gen_fields:
                            gt_tokens = self._description_tokens(gt_fields[key])
                            gen_tokens = self._description_tokens(gen_fields[key])
                            if len(gt_tokens) >= self.grpo_similarity_min_tokens and len(gen_tokens) >= self.grpo_similarity_min_tokens:
                                sim_reward += self._simple_token_overlap(gt_tokens, gen_tokens)
                    reward += sim_reward * self.grpo_similarity_scale

                rewards.append(reward)
            rows.append(rewards)
        return torch.tensor(rows, dtype=torch.float32)

    def _missing_mode_to_target_keys(self, missing_mode):
        mapping = {
            0: ("audio", "visual", "text"),
            1: ("text",),
            2: ("audio",),
            3: ("visual",),
            4: ("text", "audio"),
            5: ("text", "visual"),
            6: ("audio", "visual"),
        }
        return mapping.get(missing_mode, ("audio", "visual"))

    def _simple_token_overlap(self, gt_tokens, gen_tokens):
        gt_set = set(gt_tokens)
        gen_set = set(gen_tokens)
        if not gt_set or not gen_set:
            return 0.0
        return len(gt_set & gen_set) / len(gt_set | gen_set)

    def _description_tokens(self, text):
        return text.split()

    def _generation_length(self, text):
        return len(text.split())

    def _normalize_group_rewards(self, rewards):
        mean = rewards.mean(dim=1, keepdim=True) # 求每组的平均值
        std = rewards.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)# 求标准差 并防止除以0
        return (rewards - mean) / std  # Z 分数标准化

    def _extract_sentiment_score(self, text):
        match = re.search(r"\[Sentiment Score\]:\s*(-?\d+\.?\d*)", text) #匹配 [Sentiment Score]: 数字
        if match is None:# 匹配不到返回None
            return None
        try:# 把数字限制在 [-3, 3] 之间
            return max(-3.0, min(3.0, float(match.group(1))))
        except ValueError:
            return None
