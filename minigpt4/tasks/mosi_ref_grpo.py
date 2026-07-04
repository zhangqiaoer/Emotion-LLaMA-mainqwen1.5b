import copy

import torch

from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_standard_grpo import MOSIStandardGRPOTask


@registry.register_task("mosi_ref_grpo")
class MOSIRefGRPOTask(MOSIStandardGRPOTask):
    """
    GRPO with a frozen SFT reference model.

    This task is separate from both:
      - mosi_grpo.py: previous simplified reward-weighted SFT objective.
      - mosi_standard_grpo.py: clipped ratio objective with behavior-policy KL.

    Here, the reference model is a frozen deepcopy of the SFT-initialized model
    at the beginning of GRPO training. It is used only to compute
    ref_logprob(y|x) for KL regularization:

        policy_loss = clipped_GRPO_loss(pi_new / pi_old, advantage)
        kl_loss     = KL-like penalty between pi_new and pi_ref
        final_loss  = policy_loss + beta * kl_loss + sft_coef * SFT_loss

    Memory note:
      This keeps an extra Qwen/MiniGPT copy in memory. It is closer to official
      GRPO/PPO practice, but can be tight on 2080Ti-class GPUs.
    """

    @classmethod
    def setup_task(cls, cfg):
        task = super().setup_task(cfg)
        task.reference_model = None
        task.reference_initialized = False
        return task

    def train_step(self, model, samples):
        self._ensure_reference_model(model)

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

        batch_size = len(samples["answer"])
        repeated_samples = self._repeat_samples(samples, self.grpo_num_generations)
        repeated_samples["answer"] = [
            generated_groups[group_idx][sample_idx]
            for sample_idx in range(batch_size)
            for group_idx in range(self.grpo_num_generations)
        ]

        # Behavior-policy log-probs for the PPO/GRPO ratio.
        with torch.no_grad():
            old_token_logps, token_mask = self._response_token_logprobs(model, repeated_samples)

        # Frozen SFT reference log-probs for KL regularization.
        with torch.no_grad():
            ref_token_logps, _ = self._response_token_logprobs(self.reference_model, repeated_samples)

        self._switch_model_for_training(model)
        new_token_logps, token_mask = self._response_token_logprobs(model, repeated_samples)

        rewards = self._build_composite_rewards(generated_groups, samples)
        advantages = self._normalize_group_rewards(rewards).reshape(-1).to(new_token_logps.device)
        advantages = advantages.unsqueeze(1)

        old_token_logps = old_token_logps.detach().to(new_token_logps.device)
        ref_token_logps = ref_token_logps.detach().to(new_token_logps.device)
        token_mask = token_mask.to(new_token_logps.device)

        log_ratio = new_token_logps - old_token_logps
        ratio = torch.exp(log_ratio.clamp(min=-20.0, max=20.0))
        clipped_ratio = ratio.clamp(1.0 - self.grpo_clip_eps, 1.0 + self.grpo_clip_eps)

        objective = torch.min(ratio * advantages.detach(), clipped_ratio * advantages.detach())
        policy_loss = -(objective * token_mask).sum() / token_mask.sum().clamp_min(1)

        # Same positive KL approximation used by TRL-style GRPO implementations:
        #   exp(ref_logp - logp) - (ref_logp - logp) - 1
        ref_minus_new = ref_token_logps - new_token_logps
        kl = torch.exp(ref_minus_new.clamp(min=-20.0, max=20.0)) - ref_minus_new - 1.0
        kl_loss = (kl * token_mask).sum() / token_mask.sum().clamp_min(1)
        rl_loss = policy_loss + self.grpo_beta * kl_loss

        if self.grpo_sft_coef > 0:
            sft_loss = model(samples)["loss"]
            total_loss = rl_loss + self.grpo_sft_coef * sft_loss
        else:
            total_loss = rl_loss

        if not torch.isfinite(total_loss):
            return sum(
                p.sum() * 0.0
                for p in model.parameters()
                if p.requires_grad
            )
        return total_loss

    def _ensure_reference_model(self, model):
        if self.reference_initialized:
            return

        ref_model = copy.deepcopy(model)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

        try:
            from unsloth import FastLanguageModel

            FastLanguageModel.for_inference(ref_model.llama_model)
        except Exception:
            pass

        self.reference_model = ref_model
        self.reference_initialized = True
