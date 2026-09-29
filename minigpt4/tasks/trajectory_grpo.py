"""固定 SPI 评分器＋原始采样 token 的 clipped GRPO。

本模块不注册到旧 Runner，避免改变历史训练／选模行为。
"""

import json
import re

import torch

from minigpt4.tasks.trajectory_protocol import (
    build_actor_prompt, build_check_prompt, build_cold_start_target, extract_description,
    expected_fields, extract_reward_description, extract_trajectory_descriptions, parse_check,
    trajectory_format_score,
)


def sentiment_task_rewards(predictions, label, device, dtype=torch.float32):
    """MOSI 连续回归的三项任务奖励：距离、极性和强度一致性。"""
    valid = torch.tensor([value is not None for value in predictions], device=device)
    values = torch.tensor(
        [0.0 if value is None else value for value in predictions],
        device=device, dtype=dtype,
    ).clamp(-3.0, 3.0)
    target = torch.tensor(float(label), device=device, dtype=dtype).clamp(-3.0, 3.0)
    # 与 MAE 直接对齐；归一化后各数据集可以使用一致量级。
    distance = 1.0 - (values - target).abs() / 6.0
    # MOSI Has0 Acc2 的分类边界：非负与负类。
    polarity = ((values >= 0) == (target >= 0)).to(dtype)
    # 分开约束情感强度，避免只对极性而忽略连续分数幅度。
    intensity = 1.0 - (values.abs() - target.abs()).abs() / 3.0
    intensity = intensity.clamp(0.0, 1.0)
    zeros = torch.zeros_like(distance)
    return tuple(torch.where(valid, item, zeros) for item in (distance, polarity, intensity))


def progress_rewards(y1, y2, y3, label, device, dtype=torch.float32, tau=0.5):
    """三个阶段分数均来自 Actor 之外的冻结评分器。"""
    rows = list(zip(y1, y2, y3))
    valid = torch.tensor([all(v is not None for v in row) for row in rows], device=device)
    values = torch.tensor([
        row if all(v is not None for v in row) else (label, label, label)
        for row in rows
    ], device=device, dtype=dtype)
    errors = (values - float(label)).abs() / 6.0
    result = torch.tanh((errors[:, :-1] - errors[:, 1:]) / tau).mean(dim=1)
    return torch.where(valid, result, torch.zeros_like(result))


def group_advantages(rewards):
    if not torch.isfinite(rewards).all():
        raise ValueError("奖励包含非有限值")
    return ((rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)).detach()


def clipped_objective(logp, old_logp, ref_logp, advantage, clip=0.2, beta=0.01):
    """输入仅包含实际采样的响应 token，含真正采样到的 EOS，不含 padding。"""
    if logp.shape != old_logp.shape or logp.shape != ref_logp.shape or not logp.numel():
        raise ValueError("新／旧／参考 token 概率形状不一致")
    log_ratio = logp - old_logp.detach()
    ratio = log_ratio.exp()
    advantage = advantage.detach()
    surrogate = torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
    )
    # k3 非负 KL 估计；on-policy 采样下对 reference KL 的采样估计。
    ref_delta = ref_logp.detach() - logp
    kl = ref_delta.exp() - ref_delta - 1
    loss = -surrogate.mean() + beta * kl.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("GRPO loss 非有限，停止而非继续污染权重")
    return loss, {
        "kl": float(kl.detach().mean()),
        "clip_fraction": float(((ratio - 1).abs() > clip).float().mean().detach()),
    }


def policy_train_mode(model):
    from unsloth import FastLanguageModel
    FastLanguageModel.for_training(model.llama_model)
    model.train()
    # 禁用所有 dropout，确保 old/new probability 以及固定输入表示可比较。
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("lora_" in name)


def inference_mode(model):
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model.llama_model)
    model.eval()


def condition(model, sample, prompt):
    # 不把真实 target 交给策略前向；preparing_embedding 只借用原特征布局。
    clean = dict(sample, instruction_input=[prompt], answer=[""], description_answer=[""])
    embeds, mask, *_ = model.preparing_embedding(clean)
    if embeds.shape[0] != 1:
        raise ValueError("此验证入口固定每个 group 一个原始样本")
    embeds = embeds[:, mask[0].bool()]
    if model.llama_tokenizer.bos_token_id is not None:
        bos = torch.tensor([[model.llama_tokenizer.bos_token_id]], device=embeds.device)
        embeds = torch.cat((model.embed_tokens(bos), embeds), dim=1)
    return embeds


def stop_ids(model):
    tokenizer = model.llama_tokenizer
    ids = {tokenizer.eos_token_id}
    for word in ("<|im_end|>", "<|endoftext|>"):
        value = tokenizer.convert_tokens_to_ids(word)
        if value is not None and value != tokenizer.unk_token_id:
            ids.add(value)
    return sorted(value for value in ids if value is not None)


@torch.no_grad()
def sample_responses(model, sample, prompt, count, max_tokens, greedy=False):
    inference_mode(model)
    with model.maybe_autocast():
        embeds = condition(model, sample, prompt)
        # 完整分布、温度 1，不做 top-k/p 或重复惩罚；概率重放与行为策略一致。
        kwargs = dict(
            inputs_embeds=embeds,
            attention_mask=torch.ones(embeds.shape[:2], device=embeds.device, dtype=torch.long),
            max_new_tokens=max_tokens, num_beams=1, do_sample=not greedy,
            num_return_sequences=count, repetition_penalty=1.0,
            no_repeat_ngram_size=0, eos_token_id=stop_ids(model),
            pad_token_id=model.llama_tokenizer.pad_token_id, use_cache=True,
        )
        if not greedy:
            kwargs.update(temperature=1.0, top_p=1.0, top_k=0)
        sequences = model.llama_model.generate(**kwargs)
    responses = []
    for sequence in sequences:
        if not 0 < sequence.numel() <= max_tokens:
            raise RuntimeError("generate 返回含前缀的序列；禁止把输入 token 当作响应优化")
        ends = [i for i, value in enumerate(sequence.tolist()) if value in stop_ids(model)]
        sampled = sequence[:ends[0] + 1] if ends else sequence
        # generate() can return inference tensors, which Embedding cannot save
        # for backward when replaying the sampled response under the policy.
        ids = torch.tensor(
            sampled.tolist(), device=sequence.device, dtype=sequence.dtype
        )
        text = model.llama_tokenizer.decode(ids, skip_special_tokens=True).strip()
        responses.append({"ids": ids.detach(), "text": text, "truncated": not bool(ends)})
    return responses


def token_log_probs(model, sample, prompt, response_ids):
    """复用真实采样 IDs，不 decode/re-encode，不人为补 EOS，严格 causal shift。"""
    with model.maybe_autocast():
        embeds = condition(model, sample, prompt)
        length = embeds.shape[1]
        response_ids = response_ids.to(embeds.device)
        full = torch.cat((embeds, model.embed_tokens(response_ids[None])), dim=1)
        output = model.llama_model(
            inputs_embeds=full,
            attention_mask=torch.ones(full.shape[:2], device=full.device, dtype=torch.long),
            return_dict=True, output_hidden_states=False, use_cache=False,
        )
        logits = output.logits[0, length - 1:length - 1 + response_ids.numel()].float()
    return logits.gather(-1, response_ids[:, None]).squeeze(-1) - logits.logsumexp(-1)


def cold_start_loss(model, sample, prompt, target):
    """仅用轨迹 teacher forcing CE 建立格式和推理内容，不改动冻结评分器。"""
    tokenizer = model.llama_tokenizer
    ids = tokenizer(
        target + (tokenizer.eos_token or ""), add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0].to(model.device)
    return -token_log_probs(model, sample, prompt, ids).mean()


class TrajectoryEngine:
    def __init__(self, actor, frozen, config):
        self.actor, self.frozen, self.cfg = actor, frozen, config
        self.encoder = None
        self.observed_scores = None
        if config.observed_score_path:
            with open(config.observed_score_path, "r", encoding="utf-8") as stream:
                payload = json.load(stream)
            self.observed_scores = {
                str(key): float(value["prediction"] if isinstance(value, dict) else value)
                for key, value in payload.items()
            }
        if config.progress_weight and self.observed_scores is None:
            raise ValueError("progress reward 必须提供冻结 observed-only score 文件")
        self.reflection_judge = frozen
        if config.semantic_weight:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(config.semantic_model, device="cpu", local_files_only=True)
            self.encoder.eval()
        for parameter in frozen.parameters():
            parameter.requires_grad_(False)
        frozen.eval()
        self.current_epoch = 0

    def set_epoch(self, epoch):
        """逐轮收紧三阶段格式：早期宽松解析仅获部分奖励，后期必须严格合法。"""
        self.current_epoch = int(epoch)

    @torch.no_grad()
    def score(self, sample, description):
        if description is None:
            return None
        # 使用评分器自身的原始 prompt／特征适配，不读取 Actor 的三步 hidden states。
        self.frozen.eval()
        value = self.frozen.predict_spi_sentiment(sample, [description])["final_pred"][0]
        if not torch.isfinite(value):
            raise FloatingPointError("固定评分器返回非有限预测")
        return float(value)

    def observed_score(self, sample):
        if self.observed_scores is None:
            return None
        sample_id = str(sample["sample_id"][0])
        if sample_id not in self.observed_scores:
            raise KeyError(f"observed-only score 缺少 sample_id={sample_id}")
        return self.observed_scores[sample_id]

    def semantic_scores(self, descriptions, target):
        if self.encoder is None:
            return [0.0] * len(descriptions)
        fields = expected_fields(self.cfg.mode)
        if self.cfg.fieldwise_semantic_reward and len(fields) > 1:
            def split_fields(text):
                text = (text or "").replace(
                    "[Semantic Description]:", "[Text Description]:"
                )
                values = {}
                for field in fields:
                    match = re.search(
                        rf"\[{re.escape(field)}\]\s*:(.*?)"
                        rf"(?=\s*\[[^\[\]]+\]\s*:|\s*$)",
                        text,
                        re.S,
                    )
                    values[field] = match.group(1).strip() if match else ""
                return values

            target_fields = split_fields(target)
            candidate_fields = [split_fields(text) for text in descriptions]
            texts = ["query: " + target_fields[field] for field in fields]
            texts.extend(
                "query: " + values[field]
                for values in candidate_fields
                for field in fields
            )
            with torch.no_grad():
                vectors = self.encoder.encode(
                    texts, normalize_embeddings=True, convert_to_tensor=True,
                )
            target_vectors = vectors[:len(fields)]
            candidate_vectors = vectors[len(fields):].reshape(
                len(descriptions), len(fields), -1
            )
            # 各缺失模态等权，避免一段高相似描述掩盖另一字段缺失或跑偏。
            return (
                candidate_vectors * target_vectors.unsqueeze(0)
            ).sum(dim=-1).mean(dim=-1).cpu().tolist()
        with torch.no_grad():
            vectors = self.encoder.encode(
                ["query: " + target] + ["query: " + (text or "") for text in descriptions],
                normalize_embeddings=True, convert_to_tensor=True,
            )
        return (vectors[1:] @ vectors[0]).cpu().tolist()

    def cold_start_update(self, sample, optimizer):
        """在 GRPO 前用完整样本的 privileged semantics 进行轨迹冷启动。"""
        prompt = build_actor_prompt(
            sample["instruction_input"][0], self.cfg.mode, self.cfg.route
        )
        target = build_cold_start_target(sample, self.cfg.mode, self.cfg.route)
        policy_train_mode(self.actor)
        optimizer.zero_grad(set_to_none=True)
        loss = cold_start_loss(self.actor, sample, prompt, target)
        loss.backward()
        trainable = [p for p in self.actor.parameters() if p.requires_grad]
        norm = torch.nn.utils.clip_grad_norm_(
            trainable, self.cfg.max_grad_norm, error_if_nonfinite=True
        )
        if any(p.grad is not None for p in self.frozen.parameters()):
            raise RuntimeError("冷启动期间冻结评分器出现梯度")
        optimizer.step()
        return {"loss": float(loss.detach()), "grad_norm": float(norm)}

    def evaluate_one(self, sample, baseline=False):
        prompt = sample["instruction_input"][0]
        route = "single" if baseline else self.cfg.route
        actor_prompt = build_actor_prompt(prompt, self.cfg.mode, route)
        generator = self.frozen if baseline else self.actor
        output = sample_responses(generator, sample, actor_prompt, 1, self.cfg.max_new_tokens, True)[0]
        if baseline or route == "single":
            hypothesis, description = None, extract_description(
                output["text"], self.cfg.mode, route
            )
        else:
            hypothesis, description = extract_trajectory_descriptions(
                output["text"], self.cfg.mode, strict=True
            )
        y1 = self.observed_score(sample)
        y2 = self.score(sample, hypothesis)
        prediction = self.score(sample, description)
        # 无效输出明确记 invalid；统一按中性分数计入指标，不丢弃困难样本。
        return dict(
            sample_id=str(sample["sample_id"][0]), generated=description or "",
            trajectory=output["text"], valid=prediction is not None,
            truncated=output["truncated"], sent_pred=prediction if prediction is not None else 0.0,
            sent_gt=float(sample["sentiment"][0]), gt_text=sample["gt_description_answer"][0],
            hypothesis=hypothesis or "", observed_pred=y1, hypothesis_pred=y2,
            final_pred=prediction,
            loss=(prediction - float(sample["sentiment"][0])) ** 2 if prediction is not None else 9.0,
        )

    def update(self, sample, optimizer):
        cfg = self.cfg
        original = sample["instruction_input"][0]
        prompt = build_actor_prompt(original, cfg.mode, cfg.route)
        outputs = sample_responses(self.actor, sample, prompt, cfg.group_size, cfg.max_new_tokens)
        if cfg.route == "single":
            strict_pairs = [
                (None, extract_description(out["text"], cfg.mode, "single"))
                for out in outputs
            ]
            reward_pairs = strict_pairs
        else:
            strict_pairs = [
                extract_trajectory_descriptions(out["text"], cfg.mode, strict=True)
                for out in outputs
            ]
            reward_pairs = [
                extract_trajectory_descriptions(out["text"], cfg.mode, strict=False)
                for out in outputs
            ]
        hypotheses = [pair[0] for pair in reward_pairs]
        reward_descriptions = [pair[1] for pair in reward_pairs]
        y2_predictions = [self.score(sample, desc) for desc in hypotheses]
        predictions = [self.score(sample, desc) for desc in reward_descriptions]
        y1_value = self.observed_score(sample)
        y1_predictions = [y1_value] * len(outputs)
        format_scores = [
            trajectory_format_score(out["text"], cfg.mode, cfg.route)
            for out in outputs
        ]
        label = float(sample["sentiment"][0])
        target_description = sample["gt_description_answer"][0]
        semantic_hypothesis = self.semantic_scores(hypotheses, target_description)
        semantic_final = self.semantic_scores(reward_descriptions, target_description)
        semantic = (
            semantic_final if cfg.route == "single" else
            [0.5 * (left + right) for left, right in zip(
                semantic_hypothesis, semantic_final
            )]
        )
        checks, check_valid = [0.0] * len(outputs), [False] * len(outputs)
        if cfg.reflection_weight:
            for index, (out, desc) in enumerate(zip(outputs, reward_descriptions)):
                if desc is None:
                    continue
                check_prompt = build_check_prompt(original, cfg.mode, out["text"])
                check_output = sample_responses(self.reflection_judge, sample, check_prompt, 1, 40, True)[0]
                checks[index], check_valid[index] = parse_check(check_output["text"])
                out["reflection"] = check_output["text"]
        distance, polarity, intensity = sentiment_task_rewards(
            predictions, label, self.actor.device
        )
        semantic_tensor = torch.tensor(semantic, device=self.actor.device)
        check_tensor = torch.tensor(checks, device=self.actor.device)
        format_tensor = torch.tensor(format_scores, device=self.actor.device)
        rewards = (
            cfg.task_weight * distance
            + cfg.polarity_weight * polarity
            + cfg.intensity_weight * intensity
            + cfg.semantic_weight * semantic_tensor
            + cfg.reflection_weight * check_tensor
            + cfg.format_weight * format_tensor
        )
        strict_valid = torch.tensor([
            pair[1] is not None if cfg.route == "single"
            else all(item is not None for item in pair)
            for pair in strict_pairs
        ], device=self.actor.device)
        # 双缺失模式必须同时输出两个指定字段。若只完成一个字段，即使评分器
        # 能从残缺描述给出分数，也不能获得任何任务或语义奖励，避免策略通过
        # 省略字段缩短输出而获得相对优势（m6 的格式坍缩根因）。
        hard_multifield_gate = (
            cfg.strict_multifield_gate and len(expected_fields(cfg.mode)) > 1
        )
        # 硬门控没有宽松奖励课程；统计字段保持定义，避免训练首步异常退出。
        loose_scale = 0.0
        if hard_multifield_gate:
            curriculum_scale = strict_valid.to(dtype=rewards.dtype)
            rewards = torch.where(
                strict_valid,
                rewards,
                torch.full_like(rewards, -cfg.invalid_format_penalty),
            )
        else:
            # epoch 0/1 对宽松可解析轨迹分别保留 50%/25% 奖励；
            # 从 epoch 2 起只有严格格式能获完整 task/semantic/progress 奖励。
            loose_scale = max(0.0, 0.5 - 0.25 * self.current_epoch)
            curriculum_scale = torch.where(
                strict_valid,
                torch.ones_like(rewards),
                torch.full_like(rewards, loose_scale),
            )
            rewards = rewards * curriculum_scale
            valid_mask = torch.tensor(
                [pred is not None for pred in predictions], device=self.actor.device
            )
            rewards = torch.where(valid_mask, rewards, torch.full_like(rewards, -1.5))
        progress = (
            torch.zeros_like(rewards) if cfg.route == "single" else
            progress_rewards(
                y1_predictions, y2_predictions, predictions, label,
                self.actor.device, rewards.dtype,
            )
        )
        rewards = rewards + cfg.progress_weight * progress * curriculum_scale
        advantages = group_advantages(rewards)
        # old 和 reference 都在 optimizer.step 前一次性缓存，不随 PPO inner epoch 更新。
        policy_train_mode(self.actor)
        with torch.no_grad():
            old = [token_log_probs(self.actor, sample, prompt, out["ids"]).detach() for out in outputs]
            reference = [token_log_probs(self.frozen, sample, prompt, out["ids"]).detach() for out in outputs]
        stats = {"loss": 0.0, "kl": 0.0, "clip_fraction": 0.0}
        for _ in range(cfg.policy_epochs):
            policy_train_mode(self.actor)
            optimizer.zero_grad(set_to_none=True)
            for index, out in enumerate(outputs):
                current = token_log_probs(self.actor, sample, prompt, out["ids"])
                loss, parts = clipped_objective(
                    current, old[index], reference[index], advantages[index], cfg.clip, cfg.kl_beta
                )
                (loss / cfg.group_size).backward()
                stats["loss"] += float(loss.detach()) / cfg.group_size / cfg.policy_epochs
                for key, value in parts.items():
                    stats[key] += value / cfg.group_size / cfg.policy_epochs
            trainable = [p for p in self.actor.parameters() if p.requires_grad]
            norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm, error_if_nonfinite=True)
            if any(p.grad is not None for p in self.frozen.parameters()):
                raise RuntimeError("冻结评分器出现梯度，立即停止")
            optimizer.step()
        stats.update(
            grad_norm=float(norm), reward_mean=float(rewards.mean()),
            reward_std=float(rewards.std(unbiased=False)),
            valid_fraction=sum(p is not None for p in predictions) / len(outputs),
            strict_valid_fraction=sum(
                (pair[1] is not None if cfg.route == "single"
                 else all(item is not None for item in pair))
                for pair in strict_pairs
            ) / len(outputs),
            loose_reward_scale=loose_scale,
            format_score_mean=sum(format_scores) / len(outputs),
            hypothesis_valid_fraction=sum(x is not None for x in y2_predictions) / len(outputs),
            task_distance_mean=float(distance.mean()),
            polarity_reward_mean=float(polarity.mean()),
            intensity_reward_mean=float(intensity.mean()),
            semantic_reward_mean=float(semantic_tensor.mean()),
            semantic_hypothesis_mean=float(torch.tensor(semantic_hypothesis).mean()),
            semantic_final_mean=float(torch.tensor(semantic_final).mean()),
            progress_reward_mean=float(progress.mean()),
            mae_y1=abs(y1_value - label) if y1_value is not None else None,
            mae_y2=sum(abs(x - label) for x in y2_predictions if x is not None) /
                max(1, sum(x is not None for x in y2_predictions)),
            mae_y3=sum(abs(x - label) for x in predictions if x is not None) /
                max(1, sum(x is not None for x in predictions)),
            improve_12_fraction=sum(
                x is not None and y1_value is not None and abs(x-label) < abs(y1_value-label)
                for x in y2_predictions
            ) / len(outputs),
            improve_23_fraction=sum(
                left is not None and right is not None and abs(right-label) < abs(left-label)
                for left, right in zip(y2_predictions, predictions)
            ) / len(outputs),
            reflection_valid_fraction=sum(check_valid) / len(outputs),
            generated_tokens=sum(out["ids"].numel() for out in outputs),
        )
        records = [dict(
            text=out["text"], hypothesis=hypothesis, description=desc,
            observed_prediction=y1_value, hypothesis_prediction=y2,
            prediction=pred, reward=float(reward),
            advantage=float(adv), truncated=out["truncated"], reflection=out.get("reflection"),
        ) for out, hypothesis, desc, y2, pred, reward, adv in zip(
            outputs, hypotheses, reward_descriptions, y2_predictions,
            predictions, rewards, advantages
        )]
        return stats, records
