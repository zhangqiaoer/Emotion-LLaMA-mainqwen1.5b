#!/usr/bin/env python3
"""Prompt-only Qwen zero-shot baseline for MOSI/MOSEI/SIMS.

This is a standalone evaluation script. It does not import or modify the
MiniGPT training stack, does not load LoRA adapters, and does not consume
audio/vision tensors. The goal is to measure how far the base instruction LLM
can go from text prompts alone.

The script uses a small local registry so new datasets can be added without
touching existing project code.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer


DATASET_REGISTRY: dict[str, "DatasetSpec"] = {}


def register_dataset(name: str):
    def decorator(spec: "DatasetSpec") -> "DatasetSpec":
        DATASET_REGISTRY[name] = spec
        return spec

    return decorator


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    train_json: str
    valid_json: str
    score_min: float
    score_max: float
    language: str


register_dataset("mosi")(
    DatasetSpec(
        name="mosi",
        train_json="/home/zy/mywork/cmumosi-process/train/train.json",
        valid_json="/home/zy/mywork/cmumosi-process/valid/valid.json",
        score_min=-3.0,
        score_max=3.0,
        language="en",
    )
)
register_dataset("mosei")(
    DatasetSpec(
        name="mosei",
        train_json="/home/zy/mywork/MOSEI/train/train.json",
        valid_json="/home/zy/mywork/MOSEI/valid/valid.json",
        score_min=-3.0,
        score_max=3.0,
        language="en",
    )
)
register_dataset("sims")(
    DatasetSpec(
        name="sims",
        train_json="/home/zy/mywork/SIMS/train/train.json",
        valid_json="/home/zy/mywork/SIMS/valid/valid.json",
        score_min=-1.0,
        score_max=1.0,
        language="zh",
    )
)


MODE_CONFIG = {
    0: dict(visible=["text", "audio", "vision"]),
    1: dict(visible=["audio", "vision"]),
    2: dict(visible=["text", "vision"]),
    3: dict(visible=["text", "audio"]),
    4: dict(visible=["vision"]),
    5: dict(visible=["audio"]),
    6: dict(visible=["text"]),
}


def load_samples(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def sentiment(sample: dict[str, Any]) -> float:
    label = sample.get("label", {})
    if isinstance(label, dict) and "sentiment_score" in label:
        return float(label["sentiment_score"])
    if "sentiment_score" in sample:
        return float(sample["sentiment_score"])
    raise KeyError("Cannot find sentiment_score")


def utterance(sample: dict[str, Any]) -> str:
    return str(sample.get("utterance", sample.get("text", "")))


def build_prompt(sample: dict[str, Any], spec: DatasetSpec, mode: int) -> str:
    visible = set(MODE_CONFIG[mode]["visible"])
    text = utterance(sample)
    score_range = f"{spec.score_min:.1f} to {spec.score_max:.1f}"

    if spec.language == "zh":
        system = "你是一个情感分析助手。"
        instruction = (
            f"请根据可见输入判断情感强度。只输出一行，格式必须为：[Sentiment Score]: 数值。"
            f"数值范围是 {score_range}，保留一位小数。"
        )
        text_line = f"[Input Utterance]: {text}" if "text" in visible else "[Input Utterance]: [Missing]"
        audio_line = (
            "[Audio Input]: [Feature modality is marked visible, but no tensor is provided in this prompt-only baseline]"
            if "audio" in visible
            else "[Audio Input]: [Missing]"
        )
        vision_line = (
            "[Visual Input]: [Feature modality is marked visible, but no tensor is provided in this prompt-only baseline]"
            if "vision" in visible
            else "[Visual Input]: [Missing]"
        )
    else:
        system = "You are an emotional reasoning assistant."
        instruction = (
            f"Predict the sentiment intensity from the visible inputs. Output exactly one line: "
            f"[Sentiment Score]: <number>. The number must be one decimal in the range {score_range}."
        )
        text_line = f"[Input Utterance]: {text}" if "text" in visible else "[Input Utterance]: [Missing]"
        audio_line = (
            "[Audio Input]: [Feature modality is marked visible, but no tensor is provided in this prompt-only baseline]"
            if "audio" in visible
            else "[Audio Input]: [Missing]"
        )
        vision_line = (
            "[Visual Input]: [Feature modality is marked visible, but no tensor is provided in this prompt-only baseline]"
            if "vision" in visible
            else "[Visual Input]: [Missing]"
        )

    user = "\n".join(
        [
            instruction,
            "",
            "### INPUTS:",
            text_line,
            audio_line,
            vision_line,
            "",
            "### OUTPUT:",
        ]
    )
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def extract_score(text: str, score_min: float, score_max: float) -> float:
    patterns = [
        r"\[Sentiment Score\]\s*:\s*(-?\d+(?:\.\d+)?)",
        r"Sentiment Score\s*:\s*(-?\d+(?:\.\d+)?)",
        r"(-?\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            value = float(match.group(1))
            return max(score_min, min(score_max, value))
    return 0.0


def multiclass_acc(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    return float(np.mean(np.round(y_pred) == np.round(y_true)))


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    y_pred = np.array([r["sent_pred"] for r in rows], dtype=np.float32)
    y_true = np.array([r["sent_gt"] for r in rows], dtype=np.float32)
    mae = float(np.mean(np.abs(y_pred - y_true)))
    try:
        corr = float(np.corrcoef(y_pred, y_true)[0][1])
        if math.isnan(corr):
            corr = 0.0
    except Exception:
        corr = 0.0

    non_zero = np.array([i for i, x in enumerate(y_true) if x != 0])
    if len(non_zero) > 0:
        nz_truth = y_true[non_zero] > 0
        nz_pred = y_pred[non_zero] > 0
        non0_acc2 = float(accuracy_score(nz_truth, nz_pred))
        non0_f1 = float(f1_score(nz_truth, nz_pred, average="weighted"))
    else:
        non0_acc2 = 0.0
        non0_f1 = 0.0

    has0_truth = y_true >= 0
    has0_pred = y_pred >= 0
    return {
        "MAE": mae,
        "Corr": corr,
        "Non0_Acc2": non0_acc2,
        "Non0_F1": non0_f1,
        "Has0_Acc2": float(accuracy_score(has0_truth, has0_pred)),
        "Has0_F1": float(f1_score(has0_truth, has0_pred, average="weighted")),
        "Mult_Acc5": multiclass_acc(np.clip(y_pred, -2, 2), np.clip(y_true, -2, 2)),
        "Mult_Acc7": multiclass_acc(np.clip(y_pred, -3, 3), np.clip(y_true, -3, 3)),
        "agg_metrics": corr,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_mode(model, tokenizer, samples: list[dict[str, Any]], spec: DatasetSpec, mode: int, args) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows = []
    selected = samples[: args.limit] if args.limit else samples

    for idx, sample in enumerate(selected):
        prompt = build_prompt(sample, spec, mode)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        generated = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        gt = sentiment(sample)
        pred = extract_score(generated, spec.score_min, spec.score_max)
        rows.append(
            {
                "idx": idx,
                "sample_id": sample.get("id", str(idx)),
                "mode": mode,
                "prompt": prompt if args.save_prompt else None,
                "generated": generated,
                "sent_pred": pred,
                "sent_gt": gt,
                "utterance": utterance(sample),
            }
        )
        if (idx + 1) % args.log_every == 0:
            print(f"[{spec.name} mode{mode}] {idx + 1}/{len(selected)}")

    metrics = compute_metrics(rows)
    return rows, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASET_REGISTRY), required=True)
    parser.add_argument("--split", choices=["train", "valid"], default="valid")
    parser.add_argument("--modes", nargs="+", type=int, default=[0, 2, 3, 6])
    parser.add_argument("--model-path", default="/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/Qwen2.5-1.5b-instruct")
    parser.add_argument("--output-root", default="/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-qwen-prompt-only-zero-shot")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-prompt", action="store_true")
    args = parser.parse_args()

    spec = DATASET_REGISTRY[args.dataset]
    data_path = spec.train_json if args.split == "train" else spec.valid_json
    samples = load_samples(data_path)
    print(f"Loaded {len(samples)} {args.split} samples from {data_path}")
    print(f"Loading base Qwen without LoRA from {args.model_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    if args.split == "valid":
        output_root = Path(args.output_root) / args.dataset
    else:
        output_root = Path(args.output_root) / args.dataset / args.split
    summary = {}
    for mode in args.modes:
        rows, metrics = run_mode(model, tokenizer, samples, spec, mode, args)
        mode_dir = output_root / f"mode{mode}"
        write_jsonl(mode_dir / "results.jsonl", rows)
        (mode_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary[f"mode{mode}"] = metrics
        print(json.dumps({"dataset": args.dataset, "mode": mode, **metrics}, ensure_ascii=False, indent=2))

    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote zero-shot outputs to {output_root}")


if __name__ == "__main__":
    main()
