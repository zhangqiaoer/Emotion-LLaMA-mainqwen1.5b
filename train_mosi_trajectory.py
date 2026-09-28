"""独立 Stage2 入口：固定 SPI 评分器、三步描述、clipped GRPO 与可选 Actor 反思。"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import random
from types import SimpleNamespace

os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg-path", default="train_configs/qwenmosi_spi_temporal_mean_formal.yaml")
    parser.add_argument("--stage1-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", type=int, choices=[1, 2, 3, 4, 5, 6], default=3)
    parser.add_argument("--route", choices=["single", "trajectory"], default="trajectory")
    parser.add_argument("--reflection-weight", type=float, default=0.0)
    parser.add_argument("--observed-score-path", default="")
    parser.add_argument("--semantic-weight", type=float, default=0.1)
    parser.add_argument("--fieldwise-semantic-reward", action="store_true",
                        help="对多缺失模态的每个描述字段分别计算语义相似度后等权平均")
    parser.add_argument("--semantic-model", default="/home/zy/mywork/pretrainedModels/multilingual-e5-base")
    parser.add_argument("--format-weight", type=float, default=0.02)
    parser.add_argument("--strict-multifield-gate", action="store_true",
                        help="双缺失模式字段不完整时，禁止其获得任务/语义奖励")
    parser.add_argument("--invalid-format-penalty", type=float, default=2.0,
                        help="启用双字段硬门控时，不完整输出的固定负奖励幅度")
    parser.add_argument("--progress-weight", type=float, default=0.2)
    parser.add_argument("--task-weight", type=float, default=1.0)
    parser.add_argument("--polarity-weight", type=float, default=0.2)
    parser.add_argument("--intensity-weight", type=float, default=0.2)
    parser.add_argument("--cold-start-epochs", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--policy-epochs", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--skip-text-metrics", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--eval-split", choices=["valid", "test"], default="valid")
    parser.add_argument("--resume", help="完整 Stage2 checkpoint；包含 optimizer/RNG/配置校验")
    args = parser.parse_args()
    if args.group_size < 2 or args.policy_epochs < 1:
        parser.error("group-size >= 2，policy-epochs >= 1")
    if args.route == "single" and args.reflection_weight:
        parser.error("反思对照仅适用于三步 trajectory")
    if args.reflection_weight:
        parser.error("v3 先验证 frozen-scorer progressive reward，暂停 reflection judge")
    if args.progress_weight and not args.observed_score_path:
        parser.error("progress-weight > 0 必须指定 --observed-score-path")
    if not 0 < args.clip < 1 or args.max_new_tokens < 16:
        parser.error("clip 须在 (0,1)，max-new-tokens >= 16")
    if any(x < 0 for x in (
        args.task_weight, args.polarity_weight, args.intensity_weight,
        args.semantic_weight, args.reflection_weight, args.format_weight,
        args.invalid_format_penalty,
        args.progress_weight, args.kl_beta,
    )):
        parser.error("奖励／KL 权重不可为负")
    if args.cold_start_epochs < 0:
        parser.error("cold-start-epochs 不可为负")
    if args.smoke:
        args.train_limit, args.val_limit, args.max_epochs = 2, 2, 1
        args.skip_text_metrics = True
    return args


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    args = parse_args()
    # 提前导入 Unsloth，保留与原模型初始化相同的 patch 顺序。
    import unsloth  # noqa: F401
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from minigpt4.common.config import Config
    from minigpt4.datasets.builders.mosi_bulider import MOSIImaginationBuilder  # noqa: F401
    from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset
    from minigpt4.models.minigpt_v2 import MiniGPTv2
    from minigpt4.tasks.mosi_pretrain import MOSIPretrainTask
    from minigpt4.tasks.trajectory_grpo import TrajectoryEngine, policy_train_mode

    if not torch.cuda.is_available():
        raise RuntimeError("正式／smoke 入口需要 CUDA；纯协议测试不需要")
    checkpoint = Path(args.stage1_checkpoint).resolve(strict=True)
    output = Path(args.output_dir).resolve()
    if (output / "run_config.json").exists() and not args.resume:
        raise FileExistsError("输出目录已有运行配置，使用新目录或显式 --resume")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output / "training.log")],
    )
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = Config(SimpleNamespace(cfg_path=args.cfg_path, options=[
        f"datasets.mosi_imagination.build_info.missing_mode={args.mode}",
    ]))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source_cfg = saved.get("config", {})
    source_model_cfg = source_cfg.get("model", source_cfg.get("model_cfg", {}))
    source_build_info = (
        source_cfg.get("datasets", {})
        .get("mosi_imagination", {})
        .get("build_info", {})
    )
    # Stage 2 必须精确继承 Stage 1 的输入架构。早期 SPI-SFT Head
    # 使用 utterance-level 特征，后续版才增加 TemporalResampler；
    # 不得为了复用新配置而向旧 checkpoint 凭空添加随机模块。
    source_uses_temporal = bool(
        source_model_cfg.get("use_temporal_resampler", False)
        or any(
            "temporal_resampler" in name or "temporal_missing_tokens" in name
            for name in saved["model"]
        )
    )
    source_text_field = (
        "Text Description"
        if any(key.endswith("text_description_path") for key in source_build_info)
        else "Semantic Description"
    )
    cfg.model_cfg["use_temporal_resampler"] = source_uses_temporal
    if not source_uses_temporal:
        cfg.model_cfg["temporal_num_tokens"] = 1
    if not cfg.model_cfg.get("use_spi_sft_head"):
        raise ValueError("Stage 2 需要带有 SPI regression head 的 Stage 1 checkpoint")
    if cfg.model_cfg.get("spi_use_observed_fusion", False):
        raise ValueError("不能混入融合回归头")
    info = cfg.datasets_cfg.mosi_imagination.build_info
    if info.get("prompt_ablation_variant", "legacy_append") != "legacy_append":
        raise ValueError("固定评分器要求原 legacy_append prompt")
    if info.get("use_aligned_observed_evidence_prompt", False) or info.get("external_description_path"):
        raise ValueError("禁止隐式加入已观测描述或外部 target")
    if source_cfg:
        source_mode = source_cfg.get("datasets", {}).get("mosi_imagination", {}).get("build_info", {}).get("missing_mode")
        if source_mode is not None and int(source_mode) != args.mode:
            raise ValueError(f"Stage1 权重模式 {source_mode} 与当前 {args.mode} 不一致")
    source_state = saved["model"]
    for key in ("ckpt", "base_ckpt", "relation_ckpt"):
        cfg.model_cfg[key] = ""

    def build_model():
        model = MiniGPTv2.from_config(cfg.model_cfg)
        required = {
            name for name, _ in model.named_parameters()
            if any(part in name for part in (
                "lora_", "spi_regression_head.", "audio_temporal_resampler.",
                "vision_temporal_resampler.", "temporal_missing_tokens",
            ))
        }
        absent = required - source_state.keys()
        if absent:
            raise ValueError(f"Stage1 checkpoint 缺少关键参数：{sorted(absent)[:10]}")
        incompatible = model.load_state_dict(source_state, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"checkpoint 出现未识别参数：{incompatible.unexpected_keys[:10]}")
        return model.cuda()

    actor = build_model()
    frozen = build_model()
    del saved, source_state
    policy_train_mode(actor)
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    frozen.eval()
    trainable = {name: p for name, p in actor.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("Actor 参数冻结规则不正确")
    logging.info("Actor trainable=%d; frozen scorer trainable=0", sum(p.numel() for p in trainable.values()))
    observed_path = None
    if args.observed_score_path:
        observed_path = Path(args.observed_score_path).resolve(strict=True)
        args.observed_score_path = str(observed_path)
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=args.lr, weight_decay=0.01)
    engine = TrajectoryEngine(actor, frozen, args)
    config_record = dict(
        vars(args), stage1_sha256=sha256(checkpoint),
        observed_score_sha256=sha256(observed_path) if observed_path else None,
        implementation="trajectory-grpo-v3-frozen-state-scorers",
    )
    start_epoch, best, stale, global_step = 0, -float("inf"), 0, 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        invariant = (
            "stage1_sha256", "mode", "route", "task_weight", "polarity_weight",
            "intensity_weight", "semantic_weight", "reflection_weight",
            "format_weight", "progress_weight", "fieldwise_semantic_reward",
            "strict_multifield_gate", "invalid_format_penalty",
            "observed_score_sha256",
            "cold_start_epochs", "group_size",
            "policy_epochs", "max_new_tokens", "kl_beta", "clip", "seed",
        )
        for key in invariant:
            if state["config"][key] != config_record[key]:
                raise ValueError(f"恢复配置不一致：{key}")
        if set(state["actor"]) != set(trainable):
            raise ValueError("恢复的 Actor LoRA 参数集合不一致")
        actor.load_state_dict(state["actor"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best, stale, global_step = state["epoch"] + 1, state["best_corr"], state["stale"], state["global_step"]
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"])
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    else:
        # 建模会重置 RNG，因此加载完成后重新设置实验 seed。
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if not args.resume:
        write_json(output / "run_config.json", config_record)

    def loader(split, limit=0, epoch=0):
        dataset = MOSIImaginationDataset(
            jsonl_path=info[f"{split}_jsonl"], missing_mode=args.mode,
            audio_feat_dir=info[f"{split}_audio_feat_dir"], vision_feat_dir=info[f"{split}_vision_feat_dir"],
            text_description_path=info.get(f"{split}_text_description_path"),
            text_description_field=source_text_field,
            include_sentiment_in_answer=False, use_dynamic_spi_prompt=True,
            preserve_temporal_features=source_uses_temporal,
            prompt_ablation_variant="legacy_append",
        )
        dataset.debug_limit = -1
        selected = Subset(dataset, list(range(min(limit, len(dataset))))) if limit else dataset
        return DataLoader(selected, batch_size=1, shuffle=split == "train",
                          collate_fn=dataset.collater, num_workers=args.num_workers,
                          generator=torch.Generator().manual_seed(seed + epoch))

    def on_device(sample):
        return {key: value.cuda() if torch.is_tensor(value) else value for key, value in sample.items()}

    metrics_task = MOSIPretrainTask()
    def evaluate(epoch, baseline=False, split="valid"):
        records = []
        for sample in loader(split, args.val_limit):
            records.append(engine.evaluate_one(on_device(sample), baseline))
        if not records:
            raise ValueError("评测 split 为空")
        if args.skip_text_metrics:
            # smoke 中显式标记未计算，不把 0 当成正式文本质量结果。
            methods = (metrics_task.compute_bleu, metrics_task.compute_rouge, metrics_task.compute_bertscore)
            metrics_task.compute_bleu = metrics_task.compute_rouge = metrics_task.compute_bertscore = lambda *_: 0.0
        metrics = metrics_task.after_evaluation(records, split, epoch)
        if args.skip_text_metrics:
            metrics_task.compute_bleu, metrics_task.compute_rouge, metrics_task.compute_bertscore = methods
            for key in ("BLEU", "ROUGE", "BERTScore"):
                metrics[key] = None
        metrics["valid_fraction"] = sum(r["valid"] for r in records) / len(records)
        metrics["n_samples"] = len(records)
        process_rows = [
            row for row in records
            if row.get("observed_pred") is not None
            and row.get("hypothesis_pred") is not None
            and row.get("final_pred") is not None
        ]
        if process_rows:
            e1 = [abs(r["observed_pred"] - r["sent_gt"]) for r in process_rows]
            e2 = [abs(r["hypothesis_pred"] - r["sent_gt"]) for r in process_rows]
            e3 = [abs(r["final_pred"] - r["sent_gt"]) for r in process_rows]
            metrics.update(
                process_valid_fraction=len(process_rows) / len(records),
                process_MAE_y1=sum(e1) / len(e1),
                process_MAE_y2=sum(e2) / len(e2),
                process_MAE_y3=sum(e3) / len(e3),
                process_improve_12=sum(b < a for a, b in zip(e1, e2)) / len(e1),
                process_improve_23=sum(c < b for b, c in zip(e2, e3)) / len(e1),
            )
        tag = "stage1_baseline" if baseline else f"{split}_epoch{epoch}"
        write_json(output / f"{tag}_predictions.json", records)
        write_json(output / f"{tag}_metrics.json", metrics)
        return metrics

    def save(epoch, filename):
        payload = dict(
            actor={name: p.detach().cpu().clone() for name, p in trainable.items()},
            optimizer=optimizer.state_dict(), config=config_record, epoch=epoch,
            best_corr=best, stale=stale, global_step=global_step,
            rng_python=random.getstate(), rng_numpy=np.random.get_state(),
            rng_torch=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(),
        )
        temp = output / (filename + ".tmp")
        torch.save(payload, temp)
        temp.replace(output / filename)

    if args.evaluate:
        if not args.resume:
            raise ValueError("Stage2 单独评测必须明确 --resume checkpoint_best.pth")
        evaluate(start_epoch - 1, split=args.eval_split)
        return
    if start_epoch == 0:
        baseline = evaluate(-1, baseline=True)
        logging.info("Stage1 baseline Corr=%s", baseline["agg_metrics"])
        # 先做受监督轨迹冷启动，避免四个候选全部格式无效时 GRPO 没有优势信号。
        for cold_epoch in range(args.cold_start_epochs):
            cold_losses = []
            for sample in loader("train", args.train_limit, cold_epoch):
                stats = engine.cold_start_update(on_device(sample), optimizer)
                cold_losses.append(stats["loss"])
            write_json(
                output / f"cold_start_epoch{cold_epoch}_metrics.json",
                {"mean_ce": sum(cold_losses) / max(1, len(cold_losses)),
                 "steps": len(cold_losses)},
            )
        # 记录 cold-start 后、GRPO 前的真实三步基线。
        cold_metrics = evaluate(-1)
        if not args.smoke and cold_metrics["valid_fraction"] < 0.8:
            raise RuntimeError(
                "轨迹 cold-start 后严格有效率低于 80%，禁止启动 GRPO"
            )
    before = {name: p.detach().cpu().clone() for name, p in trainable.items()} if args.smoke else None
    frozen_checks = {name: p.detach().cpu().clone() for name, p in frozen.named_parameters()
                     if "lora_" in name or "spi_regression_head" in name} if args.smoke else None
    for epoch in range(start_epoch, args.max_epochs):
        engine.set_epoch(epoch)
        with open(output / "train_steps.jsonl", "a") as stream:
            for sample in loader("train", args.train_limit, epoch):
                global_step += 1
                stats, records = engine.update(on_device(sample), optimizer)
                row = dict(epoch=epoch, step=global_step, sample_id=str(sample["sample_id"][0]), **stats)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                if global_step <= 4 or global_step % 25 == 0:
                    logging.info("TRAIN %s", row)
                    write_json(output / f"rollout_step{global_step}.json", records)
        metrics = evaluate(epoch)
        corr = metrics["agg_metrics"]
        if corr > best:
            best, stale = corr, 0
            save(epoch, "checkpoint_best.pth")
        else:
            stale += 1
        save(epoch, "checkpoint_last.pth")
        if stale >= args.patience:
            logging.info("valid Corr 连续 %d 轮未提高，提前停止", stale)
            break
    if args.smoke:
        changed = any(not torch.equal(before[name], p.detach().cpu()) for name, p in trainable.items())
        unchanged = all(torch.equal(frozen_checks[name], p.detach().cpu())
                        for name, p in frozen.named_parameters() if name in frozen_checks)
        if not changed or not unchanged:
            raise RuntimeError(f"梯度验证失败：actor_changed={changed}, scorer_unchanged={unchanged}")
        write_json(output / "smoke_passed.json", dict(actor_changed=True, scorer_unchanged=True))
    write_json(output / "training_complete.json", dict(best_valid_corr=best, global_step=global_step))


if __name__ == "__main__":
    main()
