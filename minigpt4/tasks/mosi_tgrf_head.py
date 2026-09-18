import torch

from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_grpo import MOSIGRPOTask


@registry.register_task("mosi_tgrf_head")
class MOSITGRFHeadTask(MOSIGRPOTask):
    """使用 SPI 连续回归头评估纯描述候选的任务效用 TGRF。"""

    @classmethod
    def setup_task(cls, cfg):
        task = super().setup_task(cfg)
        # 新路线不再从文本解析分数，也不需要输出格式奖励。
        task.grpo_use_format_reward = False
        return task

    def train_step(self, model, samples):
        generated_groups = []
        with torch.no_grad():
            for _ in range(self.grpo_num_generations):
                generated = model.generate_from_samples(
                    samples,
                    max_new_tokens=self.grpo_max_new_tokens,
                    num_beams=1,
                    do_sample=True,
                    top_p=self.grpo_top_p,
                    temperature=self.grpo_temperature,
                )
                generated_groups.append(
                    [self._description_only(text) for text in generated]
                )

            batch_size = len(samples["answer"])
            repeated_samples = self._repeat_samples(
                samples, self.grpo_num_generations
            )
            flat_descriptions = [
                generated_groups[group_idx][sample_idx]
                for sample_idx in range(batch_size)
                for group_idx in range(self.grpo_num_generations)
            ]
            repeated_samples["answer"] = flat_descriptions
            repeated_samples["description_answer"] = flat_descriptions

            # 每条候选描述重新通过多模态条件序列，由 SPI 回归头直接输出连续分数。
            # 奖励计算不保留梯度，策略只通过后续优势加权 NLL 更新。
            candidate_scores = model.predict_spi_sentiment(
                repeated_samples, flat_descriptions
            )["final_pred"].reshape(batch_size, self.grpo_num_generations)
            rewards, reward_parts = self._build_head_rewards(
                generated_groups, samples, candidate_scores
            )

        self._switch_model_for_training(model)

        # 新版 forward 的总 loss 同时包含 MSE；TGRF 策略项必须严格使用描述 NLL。
        candidate_outputs = model(repeated_samples, reduction="none")
        nll_loss = candidate_outputs.get("description_loss")
        if nll_loss is None:
            raise RuntimeError(
                "TGRF-Head requires model(..., reduction='none')['description_loss']"
            )
        if nll_loss.numel() != batch_size * self.grpo_num_generations:
            raise ValueError(
                "Candidate description NLL shape does not match B*K: "
                f"{tuple(nll_loss.shape)} vs {batch_size}*{self.grpo_num_generations}"
            )

        advantages = self._normalize_group_rewards(rewards).reshape(-1)
        advantages = advantages.to(nll_loss.device, dtype=nll_loss.dtype)
        rl_loss = (nll_loss.reshape(-1) * advantages.detach()).mean()

        sft_anchor_loss = torch.zeros((), device=rl_loss.device, dtype=rl_loss.dtype)
        if self.grpo_sft_coef > 0:
            # 保留第一阶段 CE+MSE 联合目标作为轻量锚点，抑制语言能力漂移。
            sft_anchor_loss = model(samples)["loss"]
        total_loss = rl_loss + self.grpo_sft_coef * sft_anchor_loss

        reward_parts = {
            key: value.to(rl_loss.device) for key, value in reward_parts.items()
        }
        return {
            "loss": total_loss,
            "rl_loss": rl_loss.detach(),
            "sft_anchor_loss": sft_anchor_loss.detach(),
            "reward_total": rewards.mean().to(rl_loss.device),
            "reward_sentiment": reward_parts["sentiment"].mean(),
            "reward_semantic": reward_parts["semantic"].mean(),
            "reward_length": reward_parts["length"].mean(),
            "reward_std": rewards.std(unbiased=False).to(rl_loss.device),
        }

    @staticmethod
    def _description_only(text):
        """移除意外生成的分数字段，确保候选始终是纯描述文本。"""
        lines = []
        for line in str(text).splitlines():
            if line.strip().startswith("[Sentiment Score]"):
                continue
            lines.append(line)
        cleaned = "\n".join(lines).strip()
        return cleaned or "[No reliable missing-modality description]"

    def _build_head_rewards(self, generated_groups, samples, candidate_scores):
        if torch.is_tensor(samples["sentiment"]):
            labels = samples["sentiment"].detach().float().cpu()
        else:
            labels = torch.tensor(
                [float(value) for value in samples["sentiment"]],
                dtype=torch.float32,
            )
        scores = candidate_scores.detach().float().cpu()
        expected_shape = (len(labels), self.grpo_num_generations)
        if tuple(scores.shape) != expected_shape:
            raise ValueError(
                f"Candidate score shape must be {expected_shape}, got {tuple(scores.shape)}"
            )

        sentiment_rewards = -torch.abs(scores - labels[:, None])
        sentiment_rewards = sentiment_rewards * self.grpo_reward_scale
        semantic_rewards = torch.zeros_like(sentiment_rewards)
        length_rewards = torch.zeros_like(sentiment_rewards)

        gt_descriptions = [self._description_only(text) for text in samples["answer"]]
        for sample_idx, gt_description in enumerate(gt_descriptions):
            gt_tokens = self._description_tokens(gt_description)
            for group_idx in range(self.grpo_num_generations):
                candidate = generated_groups[group_idx][sample_idx]

                if self.grpo_use_length_reward:
                    token_count = self._generation_length(candidate)
                    length_rewards[sample_idx, group_idx] = (
                        self.grpo_length_bonus
                        if 5 <= token_count <= 220
                        else -self.grpo_length_bonus
                    )

                if self.grpo_use_similarity_reward:
                    candidate_tokens = self._description_tokens(candidate)
                    if (
                        len(gt_tokens) >= self.grpo_similarity_min_tokens
                        and len(candidate_tokens) >= self.grpo_similarity_min_tokens
                    ):
                        semantic_rewards[sample_idx, group_idx] = (
                            self._simple_token_overlap(gt_tokens, candidate_tokens)
                            * self.grpo_similarity_scale
                        )

        total_rewards = sentiment_rewards + semantic_rewards + length_rewards
        return total_rewards, {
            "sentiment": sentiment_rewards,
            "semantic": semantic_rewards,
            "length": length_rewards,
        }
