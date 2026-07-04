import torch
import torch.nn.functional as F

from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_grpo import MOSIGRPOTask


@registry.register_task("mosi_standard_grpo")
class MOSIStandardGRPOTask(MOSIGRPOTask):
    """
    Standard GRPO-style objective for MOSI.

    This is kept separate from mosi_grpo.py so the previous simplified GRPO
    experiments remain reproducible. The objective uses grouped rewards,
    normalized advantages, old/current response log-probs, and a clipped ratio
    surrogate loss.

    Difference from the previous mosi_grpo.py:
      - Previous version: loss = NLL(generated_answer) * normalized_advantage.
        It is closer to reward-weighted SFT because it directly weights
        supervised CE loss by reward.
      - This version: loss uses policy-gradient ratio
        exp(log pi_new(answer|prompt) - log pi_old(answer|prompt)) and clips the
        ratio. This is the key PPO/GRPO-style trust-region mechanism.

    We still use the existing MiniGPT multimodal sample format, because TRL's
    official GRPOTrainer expects text-only HuggingFace prompts and cannot
    directly consume this project's audio_feature / vision_feature samples.
    """

    @classmethod
    def setup_task(cls, cfg):
        task = super().setup_task(cfg)
        run_cfg = cfg.run_cfg
        task.grpo_clip_eps = float(run_cfg.get("grpo_clip_eps", 0.2))
        task.grpo_beta = float(run_cfg.get("grpo_beta", 0.0))
        return task

    def train_step(self, model, samples):
        # -------- 1. Rollout / sampling stage --------
        # GRPO first samples several completions for the same prompt.
        # For each training sample, we generate K answers:
        #   y_1, y_2, ..., y_K ~ pi_old(. | x)
        # These K answers form one comparison group.
        #
        # In PPO/GRPO language, the model used to generate these answers is the
        # behavior policy / old policy. We put it in eval mode and disable grad
        # so dropout does not inject training noise during rollout.
        model.eval()
        generated_groups = []
        with torch.no_grad():
            for _ in range(self.grpo_num_generations):
                generated_groups.append(
                    model.generate_from_samples(
                        samples,
                        max_new_tokens=self.grpo_max_new_tokens,
                        num_beams=1,
                        do_sample=True,
                        top_p=self.grpo_top_p,
                        temperature=self.grpo_temperature,
                    )
                )

        # -------- 2. Flatten grouped rollouts into a normal batch --------
        # generated_groups layout:
        #   generated_groups[group_idx][sample_idx]
        #
        # repeated_samples layout after flattening:
        #   sample0_gen0, sample0_gen1, ..., sample0_genK,
        #   sample1_gen0, sample1_gen1, ..., sample1_genK, ...
        #
        # This is important because the reward tensor is later reshaped in the
        # same order: [batch_size, num_generations] -> flat.
        batch_size = len(samples["answer"])
        repeated_samples = self._repeat_samples(samples, self.grpo_num_generations)
        repeated_samples["answer"] = [
            generated_groups[group_idx][sample_idx]
            for sample_idx in range(batch_size)
            for group_idx in range(self.grpo_num_generations)
        ]

        # -------- 3. Compute old-policy log-probs --------
        # old_token_logps is log pi_old(y_t | x, y_<t) for each generated token.
        # It is detached because it is a fixed baseline from the behavior policy.
        #
        # We do not keep a second frozen reference model here. Instead, we use
        # the rollout policy before the update as old policy, which is the
        # minimal GRPO/PPO-style implementation that fits this custom MiniGPT
        # multimodal stack and 2080Ti-class GPU memory.
        with torch.no_grad():
            old_token_logps, token_mask = self._response_token_logprobs(model, repeated_samples)

        # -------- 4. Compute current-policy log-probs --------
        # Now enable training mode and compute log pi_new for exactly the same
        # generated answers. Gradients flow only through new_token_logps.
        self._switch_model_for_training(model)
        new_token_logps, token_mask = self._response_token_logprobs(model, repeated_samples)

        # -------- 5. Reward and group-relative advantage --------
        # Reward is still your composite reward:
        #   sentiment closeness + format bonus + length bonus + description overlap
        #
        # GRPO does not train a value/critic model. It normalizes rewards inside
        # each group of K completions for the same prompt:
        #   A_i = (r_i - mean(r_group)) / std(r_group)
        #
        # So the model learns which answer is better relative to other answers
        # for the same prompt, not just whether its absolute reward is large.
        rewards = self._build_composite_rewards(generated_groups, samples)
        advantages = self._normalize_group_rewards(rewards).reshape(-1).to(new_token_logps.device)
        advantages = advantages.unsqueeze(1)

        old_token_logps = old_token_logps.detach().to(new_token_logps.device)
        token_mask = token_mask.to(new_token_logps.device)

        # -------- 6. Standard clipped GRPO/PPO-style ratio objective --------
        # For each answer token:
        #   ratio = pi_new(token) / pi_old(token)
        #         = exp(log pi_new - log pi_old)
        #
        # If advantage > 0, increasing this ratio makes the sampled answer more
        # likely. If advantage < 0, decreasing this ratio makes it less likely.
        #
        # Clipping prevents one update from moving the policy too far:
        #   min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
        #
        # This clipped ratio is the main difference from your old implementation.
        log_ratio = new_token_logps - old_token_logps
        ratio = torch.exp(log_ratio.clamp(min=-20.0, max=20.0))
        clipped_ratio = ratio.clamp(1.0 - self.grpo_clip_eps, 1.0 + self.grpo_clip_eps)

        objective = torch.min(ratio * advantages.detach(), clipped_ratio * advantages.detach())
        # token_mask selects only answer tokens. Prompt / padding positions do
        # not contribute to the policy loss.
        policy_loss = -(objective * token_mask).sum() / token_mask.sum().clamp_min(1)

        if self.grpo_beta > 0:
            # Lightweight KL to the behavior policy used for sampling. This avoids
            # keeping a full reference model copy on 2080 Ti-class GPUs.
            ref_minus_new = old_token_logps - new_token_logps
            kl = torch.exp(ref_minus_new.clamp(min=-20.0, max=20.0)) - ref_minus_new - 1.0
            kl_loss = (kl * token_mask).sum() / token_mask.sum().clamp_min(1)
            rl_loss = policy_loss + self.grpo_beta * kl_loss
        else:
            rl_loss = policy_loss

        # -------- 7. Optional SFT anchor --------
        # A small supervised loss on the ground-truth answer keeps the model from
        # drifting into reward hacking or malformed generations. This matches
        # your previous setting: final loss = GRPO loss + 0.05 * SFT loss.
        if self.grpo_sft_coef > 0:
            sft_loss = model(samples)["loss"]
            total_loss = rl_loss + self.grpo_sft_coef * sft_loss
        else:
            total_loss = rl_loss

        if not torch.isfinite(total_loss):
            # A non-finite RL loss can corrupt LoRA weights and make the next
            # sampling step crash inside torch.multinomial. Keep the step valid
            # and zero-gradient instead of updating from NaN/inf.
            return sum(
                p.sum() * 0.0
                for p in model.parameters()
                if p.requires_grad
            )
        return total_loss

    def _response_token_logprobs(self, model, samples):
        # Build the exact same multimodal input embeddings as model.forward():
        #   prompt text embedding + audio/vision feature embeddings + answer tokens
        #
        # We cannot rely on plain tokenizer input_ids because this project feeds
        # audio_feature and vision_feature as learned embeddings inside the
        # prompt. That is why this helper lives in the custom task rather than
        # using TRL's text-only GRPOTrainer path.
        cond_embeds, cond_atts, regress_embeds, regress_atts, part_targets, _ = (
            model.preparing_embedding(samples)
        )
        inputs_embeds, attention_mask, input_lens = model.concat_emb_input_output(
            cond_embeds, cond_atts, regress_embeds, regress_atts
        )

        # Keep BOS behavior aligned with the original MiniGPT forward().
        bos_offset = 0
        if model.llama_tokenizer.bos_token_id is not None:
            bos = torch.ones_like(part_targets[:, :1]) * model.llama_tokenizer.bos_token_id
            bos_embeds = model.embed_tokens(bos)
            bos_atts = cond_atts[:, :1]
            inputs_embeds = torch.cat([bos_embeds, inputs_embeds], dim=1)
            attention_mask = torch.cat([bos_atts, attention_mask], dim=1)
            bos_offset = 1

        # targets marks only generated answer tokens with token ids.
        # Prompt tokens, feature embeddings and padding are set to -100.
        # Later token_mask = targets != -100 selects the response span.
        targets = torch.ones(
            [inputs_embeds.shape[0], inputs_embeds.shape[1]],
            dtype=torch.long,
            device=model.device,
        ).fill_(-100)
        for i, target in enumerate(part_targets):
            start = input_lens[i] + bos_offset
            targets[i, start : start + len(target)] = target

        with model.maybe_autocast():
            outputs = model.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=None,
            )

        # Causal LM alignment:
        # logits[:, t] predicts labels[:, t+1], so both are shifted by one.
        shift_logits = outputs.logits[..., :-1, :].contiguous().float()
        shift_logits = torch.nan_to_num(
            shift_logits, nan=0.0, posinf=80.0, neginf=-80.0
        ).clamp(min=-80.0, max=80.0)
        shift_labels = targets[..., 1:].contiguous()
        token_mask = shift_labels.ne(-100)
        safe_labels = shift_labels.masked_fill(~token_mask, 0).to(shift_logits.device)

        # Convert logits to log probabilities and gather the log-prob of the
        # actual sampled token at each answer position.
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
        token_logps = token_logps.masked_fill(~token_mask, 0.0)
        return token_logps, token_mask
