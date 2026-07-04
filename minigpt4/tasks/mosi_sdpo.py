import copy
import re

import torch
import torch.nn.functional as F

from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_standard_grpo import MOSIStandardGRPOTask


@registry.register_task("mosi_sdpo")
class MOSISDPOTask(MOSIStandardGRPOTask):
    """
    Self-Distillation Policy Optimization adapted to MOSI.

    This is an independent experiment line. It does not modify the previous
    SFT, simplified GRPO, standard GRPO, or reference-GRPO tasks.

    Core idea:
      1. Sample responses from the current policy under the normal MOSI prompt.
      2. Build rich textual feedback from the environment signal available in
         MOSI training: ground-truth sentiment, predicted sentiment, and format
         checks. We do not use an external teacher model.
      3. Re-evaluate the same sampled response with the same model conditioned
         on that feedback. This feedback-conditioned pass is the self-teacher.
      4. Distill the teacher's next-token distribution back into the normal
         student policy with a token-level top-k distillation loss.

    This follows the SDPO spirit from "Reinforcement Learning via
    Self-Distillation": convert scalar/rich feedback into dense token-level
    learning signal using the current model as a feedback-informed teacher.
    """

    @classmethod
    def setup_task(cls, cfg):
        task = super().setup_task(cfg)
        run_cfg = cfg.run_cfg
        task.sdpo_top_k = int(run_cfg.get("sdpo_top_k", 64))
        task.sdpo_distill_coef = float(run_cfg.get("sdpo_distill_coef", 1.0))
        task.sdpo_reward_weighting = bool(run_cfg.get("sdpo_reward_weighting", True))
        return task

    def train_step(self, model, samples):
        # 1) On-policy rollout from the normal student prompt.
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
        sampled_answers = [
            generated_groups[group_idx][sample_idx]
            for sample_idx in range(batch_size)
            for group_idx in range(self.grpo_num_generations)
        ]
        repeated_samples["answer"] = sampled_answers

        # 2) Build feedback-conditioned self-teacher samples. The answer is the
        # same sampled response; only the context is augmented with feedback.
        feedbacks = self._build_sdpo_feedbacks(generated_groups, samples)
        teacher_samples = self._make_teacher_samples(repeated_samples, feedbacks)

        # 3) Teacher distribution: same model, same response, feedback visible.
        with torch.no_grad():
            teacher_logits, token_mask = self._response_token_logits(model, teacher_samples)
            teacher_logits = teacher_logits.detach()

        # 4) Student distribution: same model, same response, original prompt.
        self._switch_model_for_training(model)
        student_logits, token_mask = self._response_token_logits(model, repeated_samples)
        token_mask = token_mask.to(student_logits.device)

        distill_loss = self._topk_distillation_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits.to(student_logits.device),
            token_mask=token_mask,
        )

        if self.sdpo_reward_weighting:
            # If all generations are equally good/bad, GRPO-style advantages
            # collapse. SDPO still has token-level feedback, so this weight is
            # deliberately mild and non-negative rather than a signed advantage.
            rewards = self._build_composite_rewards(generated_groups, samples)
            weights = rewards.reshape(-1).to(student_logits.device)
            weights = weights - weights.min()
            weights = weights / weights.mean().clamp_min(1e-6)
            weights = weights.clamp(min=0.25, max=2.0)
            distill_loss = self._topk_distillation_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits.to(student_logits.device),
                token_mask=token_mask,
                sample_weights=weights,
            )

        total_loss = self.sdpo_distill_coef * distill_loss

        # A small SFT anchor keeps formatting and the original semantic target
        # stable. This mirrors the stabilization used in your GRPO experiments.
        if self.grpo_sft_coef > 0:
            sft_loss = model(samples)["loss"]
            total_loss = total_loss + self.grpo_sft_coef * sft_loss

        if not torch.isfinite(total_loss):
            return sum(p.sum() * 0.0 for p in model.parameters() if p.requires_grad)
        return total_loss

    def _make_teacher_samples(self, repeated_samples, feedbacks):
        teacher_samples = copy.copy(repeated_samples)
        teacher_samples["instruction_input"] = [
            self._append_feedback_to_prompt(prompt, feedback)
            for prompt, feedback in zip(repeated_samples["instruction_input"], feedbacks)
        ]
        return teacher_samples

    def _append_feedback_to_prompt(self, prompt, feedback):
        if "### OUTPUT:" in prompt:
            prefix = prompt.rsplit("### OUTPUT:", 1)[0].rstrip()
            return (
                f"{prefix}\n\n"
                f"### FEEDBACK:\n{feedback}\n\n"
                f"Use the feedback to reassess the response token by token. "
                f"Prefer tokens that are consistent with the feedback and the required output schema.\n\n"
                f"### OUTPUT:"
            )
        return (
            f"{prompt.rstrip()}\n\n"
            f"### FEEDBACK:\n{feedback}\n\n"
            f"### OUTPUT:"
        )

    def _build_sdpo_feedbacks(self, generated_groups, samples):
        if torch.is_tensor(samples["sentiment"]):
            labels = samples["sentiment"].detach().float().cpu().tolist()
        else:
            labels = [float(x) for x in samples["sentiment"]]

        missing_modes = samples.get("missing_mode", 6)
        if torch.is_tensor(missing_modes):
            missing_modes = missing_modes.detach().cpu().tolist()
        if not isinstance(missing_modes, list):
            missing_modes = [missing_modes] * len(labels)

        feedbacks = []
        for sample_idx, label in enumerate(labels):
            target_keys = self._missing_mode_to_target_keys(int(missing_modes[sample_idx]))
            for group_idx in range(self.grpo_num_generations):
                text = generated_groups[group_idx][sample_idx]
                pred = self._extract_sentiment_score(text)
                fields = self._extract_target_fields(text)

                lines = []
                lines.append(f"Ground-truth sentiment score: {label:.1f}.")
                if pred is None:
                    lines.append("The response does not contain a parseable [Sentiment Score].")
                    lines.append("The final line must be exactly '[Sentiment Score]: <number>'.")
                else:
                    diff = pred - label
                    lines.append(f"Predicted sentiment score: {pred:.1f}.")
                    if abs(diff) <= 0.25:
                        lines.append("The sentiment score is close to the ground truth; preserve this direction.")
                    elif diff > 0:
                        lines.append("The predicted sentiment is too positive; reduce positive wording and lower the score.")
                    else:
                        lines.append("The predicted sentiment is too negative; reduce negative wording and raise the score.")

                missing_fields = [key for key in target_keys if key not in fields]
                if missing_fields:
                    lines.append(
                        "Missing required semantic fields: "
                        + ", ".join(self._field_name(k) for k in missing_fields)
                        + "."
                    )

                if "[Sentiment Score]" not in text:
                    lines.append("The response must include the [Sentiment Score] field.")
                lines.append("Keep only the requested fields and keep the original field order.")
                feedbacks.append(" ".join(lines))
        return feedbacks

    def _field_name(self, key):
        return {
            "text": "[Utterance]",
            "audio": "[Audio Description]",
            "visual": "[Visual Description]",
        }.get(key, key)

    def _response_token_logits(self, model, samples):
        cond_embeds, cond_atts, regress_embeds, regress_atts, part_targets, _ = (
            model.preparing_embedding(samples)
        )
        inputs_embeds, attention_mask, input_lens = model.concat_emb_input_output(
            cond_embeds, cond_atts, regress_embeds, regress_atts
        )

        bos_offset = 0
        if model.llama_tokenizer.bos_token_id is not None:
            bos = torch.ones_like(part_targets[:, :1]) * model.llama_tokenizer.bos_token_id
            bos_embeds = model.embed_tokens(bos)
            bos_atts = cond_atts[:, :1]
            inputs_embeds = torch.cat([bos_embeds, inputs_embeds], dim=1)
            attention_mask = torch.cat([bos_atts, attention_mask], dim=1)
            bos_offset = 1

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

        shift_logits = outputs.logits[..., :-1, :].contiguous().float()
        shift_logits = torch.nan_to_num(
            shift_logits, nan=0.0, posinf=80.0, neginf=-80.0
        ).clamp(min=-80.0, max=80.0)
        shift_labels = targets[..., 1:].contiguous()
        token_mask = shift_labels.ne(-100)

        # Feedback changes prompt length, so full teacher/student sequences do
        # not align position-wise. Compact both sides to response-token logits:
        #   [batch, full_seq, vocab] -> [batch, response_seq, vocab]
        # The response text is identical for student and teacher, so these
        # compacted positions are aligned by generated-answer token index.
        lengths = token_mask.sum(dim=1)
        max_len = int(lengths.max().item()) if lengths.numel() else 0
        compact_logits = shift_logits.new_zeros(
            shift_logits.shape[0], max_len, shift_logits.shape[-1]
        )
        compact_mask = torch.zeros(
            shift_logits.shape[0],
            max_len,
            dtype=torch.bool,
            device=shift_logits.device,
        )
        for i in range(shift_logits.shape[0]):
            idx = token_mask[i].nonzero(as_tuple=False).squeeze(-1)
            n = idx.numel()
            if n > 0:
                compact_logits[i, :n] = shift_logits[i, idx]
                compact_mask[i, :n] = True

        return compact_logits, compact_mask

    def _topk_distillation_loss(
        self,
        student_logits,
        teacher_logits,
        token_mask,
        sample_weights=None,
    ):
        seq_len = min(student_logits.shape[1], teacher_logits.shape[1], token_mask.shape[1])
        student_logits = student_logits[:, :seq_len]
        teacher_logits = teacher_logits[:, :seq_len]
        token_mask = token_mask[:, :seq_len]

        k = min(self.sdpo_top_k, teacher_logits.shape[-1])
        with torch.no_grad():
            teacher_top_vals, teacher_top_idx = torch.topk(teacher_logits, k=k, dim=-1)
            teacher_probs = F.softmax(teacher_top_vals, dim=-1)

        student_top_vals = torch.gather(student_logits, dim=-1, index=teacher_top_idx)
        student_log_probs = F.log_softmax(student_top_vals, dim=-1)
        per_token_loss = -(teacher_probs * student_log_probs).sum(dim=-1)

        mask = token_mask.float()
        if sample_weights is not None:
            shape = [sample_weights.shape[0]] + [1] * (per_token_loss.dim() - 1)
            mask = mask * sample_weights.view(*shape)

        return (per_token_loss * mask).sum() / mask.sum().clamp_min(1.0)
