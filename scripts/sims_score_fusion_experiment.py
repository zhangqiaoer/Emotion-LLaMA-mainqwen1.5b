#!/usr/bin/env python3
"""SIMS post-hoc score fusion diagnostics.

This is a standalone experiment script. It does not import or modify training
code. It reads existing validation predictions from:

  - SIMS Direct
  - SIMS Semantic SFT formatfix
  - SIMS GRPO
  - Qwen prompt-only zero-shot

and evaluates simple score-level combinations.

Two result types are reported:

  1. Fixed fusion: no label tuning, e.g. average(direct, zero-shot).
  2. Valid-tuned fusion: a diagnostic upper bound found by grid-searching
     weights on the same validation split. This is useful for judging whether
     the signals are complementary, but should not be used as a fair test result.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


CKPT_ROOT = Path("/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints")
VALID_SIZE = 456
MODES = [0, 2, 3, 6]


@dataclass(frozen=True)
class RunSpec:
    name: str
    root: Path


RUNS = {
    "direct": RunSpec("direct", CKPT_ROOT / "save_checkpoint-sims-qwen1.5b-direct"),
    "sft": RunSpec("sft", CKPT_ROOT / "save_checkpoint-sims-qwen1.5b-formatfix"),
    "grpo": RunSpec("grpo", CKPT_ROOT / "save_checkpoint-sims-qwen1.5b-grpo"),
}
ZERO_ROOT = CKPT_ROOT / "save_checkpoint-qwen-prompt-only-zero-shot" / "sims"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not JSONL") from exc
    return rows


def parse_best_epoch(log_path: Path) -> int:
    best_epoch = None
    best_metric = None
    metric_re = re.compile(r'"valid_agg_metrics"\s*:\s*(-?\d+(?:\.\d+)?)')
    epoch_re = re.compile(r'"valid_best_epoch"\s*:\s*(\d+)')
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            mm = metric_re.search(line)
            em = epoch_re.search(line)
            if mm and em:
                metric = float(mm.group(1))
                epoch = int(em.group(1))
                if best_metric is None or metric > best_metric:
                    best_metric = metric
                    best_epoch = epoch
    if best_epoch is None:
        raise ValueError(f"Cannot parse best epoch from {log_path}")
    return best_epoch


def latest_run_dir(root: Path, mode: int) -> Path:
    mode_dir = root / f"mode{mode}"
    candidates = [p for p in mode_dir.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No run dirs under {mode_dir}")
    # Prefer the run whose log contains the best checkpoint used in summaries;
    # in current experiments there is only one per mode for direct/sft and the
    # best/latest run is appropriate for GRPO mode2 duplicates.
    return sorted(candidates, key=lambda p: p.name)[-1]


def result_file(run_dir: Path) -> Path:
    files = sorted((run_dir / "result").glob("results_*.json"))
    if not files:
        raise FileNotFoundError(f"No results_*.json under {run_dir / 'result'}")
    return files[-1]


def best_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(result_file(run_dir))
    best_epoch = parse_best_epoch(run_dir / "log.txt")
    start = best_epoch * VALID_SIZE
    end = start + VALID_SIZE
    if end > len(rows):
        raise ValueError(
            f"{run_dir}: best epoch slice [{start}:{end}] exceeds {len(rows)} rows"
        )
    return rows[start:end]


def load_mode_sources(mode: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    sources: dict[str, np.ndarray] = {}
    y_true = None

    for name, spec in RUNS.items():
        rows = best_rows(latest_run_dir(spec.root, mode))
        if y_true is None:
            y_true = np.array([float(r["sent_gt"]) for r in rows], dtype=np.float32)
        sources[f"{name}_gen"] = np.array([float(r["sent_pred"]) for r in rows], dtype=np.float32)
        if "sent_head_pred" in rows[0]:
            sources[f"{name}_head"] = np.array(
                [float(r.get("sent_head_pred", 0.0)) for r in rows], dtype=np.float32
            )

    zero_rows = read_jsonl(ZERO_ROOT / f"mode{mode}" / "results.jsonl")
    sources["zero"] = np.array([float(r["sent_pred"]) for r in zero_rows], dtype=np.float32)
    if y_true is None:
        y_true = np.array([float(r["sent_gt"]) for r in zero_rows], dtype=np.float32)
    return sources, y_true


def clip_sims(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -1.0, 1.0)


def metrics(pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    pred = clip_sims(pred.astype(np.float32))
    y_true = y_true.astype(np.float32)
    mae = float(np.mean(np.abs(pred - y_true)))
    corr = float(np.corrcoef(pred, y_true)[0][1])
    if np.isnan(corr):
        corr = 0.0
    non_zero = np.array([i for i, x in enumerate(y_true) if x != 0])
    if len(non_zero):
        nz_truth = y_true[non_zero] > 0
        nz_pred = pred[non_zero] > 0
        non0_acc2 = float(accuracy_score(nz_truth, nz_pred))
        non0_f1 = float(f1_score(nz_truth, nz_pred, average="weighted"))
    else:
        non0_acc2 = 0.0
        non0_f1 = 0.0
    has0_truth = y_true >= 0
    has0_pred = pred >= 0
    return {
        "MAE": mae,
        "Corr": corr,
        "Non0_Acc2": non0_acc2,
        "Non0_F1": non0_f1,
        "Has0_Acc2": float(accuracy_score(has0_truth, has0_pred)),
        "Has0_F1": float(f1_score(has0_truth, has0_pred, average="weighted")),
    }


def average_sources(sources: dict[str, np.ndarray], keys: list[str], weights: list[float] | None = None) -> np.ndarray:
    if weights is None:
        weights = [1.0 / len(keys)] * len(keys)
    out = np.zeros_like(next(iter(sources.values())))
    for key, weight in zip(keys, weights):
        out += sources[key] * weight
    return clip_sims(out)


def fixed_experiments(sources: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    experiments = {}
    for key, value in sources.items():
        experiments[key] = clip_sims(value)
    candidates = [
        ("avg_direct_zero", ["direct_gen", "zero"]),
        ("avg_grpo_zero", ["grpo_gen", "zero"]),
        ("avg_direct_grpo_zero", ["direct_gen", "grpo_gen", "zero"]),
        ("avg_direct_head_zero", ["direct_head", "zero"]),
        ("avg_direct_head_grpo_zero", ["direct_head", "grpo_gen", "zero"]),
        ("avg_all_gen", ["direct_gen", "sft_gen", "grpo_gen", "zero"]),
        ("avg_all_heads_zero", ["direct_head", "sft_head", "grpo_head", "zero"]),
    ]
    for name, keys in candidates:
        if all(k in sources for k in keys):
            experiments[name] = average_sources(sources, keys)
    return experiments


def tuned_weight_search(sources: dict[str, np.ndarray], y_true: np.ndarray) -> tuple[str, list[str], list[float], dict[str, float], np.ndarray]:
    key_sets = [
        ["direct_gen", "zero"],
        ["direct_head", "zero"],
        ["grpo_gen", "zero"],
        ["direct_gen", "grpo_gen", "zero"],
        ["direct_head", "grpo_gen", "zero"],
        ["direct_head", "sft_head", "grpo_head", "zero"],
    ]
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    best = None
    for keys in key_sets:
        if not all(k in sources for k in keys):
            continue
        for weights in itertools.product(grid, repeat=len(keys)):
            total = sum(weights)
            if total <= 0:
                continue
            norm = [w / total for w in weights]
            pred = average_sources(sources, keys, norm)
            m = metrics(pred, y_true)
            score = (m["Corr"], -m["MAE"])
            if best is None or score > best[0]:
                best = (score, keys, norm, m, pred)
    if best is None:
        raise RuntimeError("No valid tuned fusion candidates")
    _, keys, weights, m, pred = best
    return "valid_tuned_" + "_".join(keys), keys, weights, m, pred


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CKPT_ROOT / "save_checkpoint-sims-qwen1.5b-score-fusion",
    )
    parser.add_argument("--modes", nargs="+", type=int, default=MODES)
    args = parser.parse_args()

    summary: dict[str, Any] = {}
    for mode in args.modes:
        sources, y_true = load_mode_sources(mode)
        mode_dir = args.output_dir / f"mode{mode}"
        mode_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        for name, pred in fixed_experiments(sources).items():
            m = metrics(pred, y_true)
            rows.append({"mode": mode, "method": name, "type": "fixed", **m})
            write_jsonl(
                mode_dir / f"{name}.jsonl",
                [
                    {"idx": i, "sent_pred": float(p), "sent_gt": float(g)}
                    for i, (p, g) in enumerate(zip(pred, y_true))
                ],
            )

        tuned_name, tuned_keys, tuned_weights, tuned_metrics, tuned_pred = tuned_weight_search(
            sources, y_true
        )
        rows.append(
            {
                "mode": mode,
                "method": tuned_name,
                "type": "valid_tuned_upper_bound",
                "keys": tuned_keys,
                "weights": tuned_weights,
                **tuned_metrics,
            }
        )
        write_jsonl(
            mode_dir / "valid_tuned_best.jsonl",
            [
                {"idx": i, "sent_pred": float(p), "sent_gt": float(g)}
                for i, (p, g) in enumerate(zip(tuned_pred, y_true))
            ],
        )

        rows = sorted(rows, key=lambda r: r["Corr"], reverse=True)
        summary[f"mode{mode}"] = rows
        (mode_dir / "metrics.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nmode{mode}")
        for row in rows[:8]:
            print(
                row["method"],
                row["type"],
                "MAE",
                round(row["MAE"], 4),
                "Corr",
                round(row["Corr"], 4),
                "Acc2",
                round(row["Non0_Acc2"], 4),
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote SIMS score fusion diagnostics to {args.output_dir}")


if __name__ == "__main__":
    main()
