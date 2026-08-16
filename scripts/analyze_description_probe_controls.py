#!/usr/bin/env python3
"""对 description-only probe 的 Correct/Zero/Shuffle 做配对 bootstrap。"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 sample_id 对齐描述探针预测并计算配对 bootstrap 置信区间。"
    )
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--modes", type=int, nargs="+", default=[2, 3, 6])
    parser.add_argument(
        "--controls", nargs="+", default=["zero", "global_shuffle"]
    )
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def latest_result(eval_root: Path, condition: str, mode: int) -> Path:
    pattern = str(
        eval_root
        / "valid"
        / "best"
        / condition
        / f"mode{mode}"
        / "20*"
        / "result"
        / "sample_results_valid_*.jsonl"
    )
    candidates = [Path(path) for path in glob.glob(pattern)]
    if not candidates:
        raise FileNotFoundError(f"没有找到结果文件：{pattern}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_predictions(path: Path) -> dict[str, tuple[float, float]]:
    records: dict[str, tuple[float, float]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id", "")).strip()
            if not sample_id:
                raise ValueError(f"{path}:{line_number} 缺少 sample_id")
            if sample_id in records:
                raise ValueError(f"{path}:{line_number} sample_id 重复：{sample_id}")
            records[sample_id] = (float(row["sent_gt"]), float(row["sent_pred"]))
    return records


def align_pair(
    correct: dict[str, tuple[float, float]],
    control: dict[str, tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 严格要求两种条件覆盖同一批样本，避免非配对比较夸大差异。
    if set(correct) != set(control):
        missing = sorted(set(correct).symmetric_difference(control))[:5]
        raise ValueError(f"两种条件的 sample_id 集合不同，示例：{missing}")
    sample_ids = sorted(correct)
    labels = np.asarray([correct[key][0] for key in sample_ids], dtype=np.float64)
    control_labels = np.asarray(
        [control[key][0] for key in sample_ids], dtype=np.float64
    )
    if not np.array_equal(labels, control_labels):
        raise ValueError("两种条件的标签不一致，拒绝进行配对检验")
    correct_pred = np.asarray(
        [correct[key][1] for key in sample_ids], dtype=np.float64
    )
    control_pred = np.asarray(
        [control[key][1] for key in sample_ids], dtype=np.float64
    )
    return labels, correct_pred, control_pred


def safe_corr(labels: np.ndarray, predictions: np.ndarray) -> float:
    if np.std(labels) == 0 or np.std(predictions) == 0:
        return 0.0
    return float(np.corrcoef(labels, predictions)[0, 1])


def metric_improvements(
    labels: np.ndarray,
    correct_pred: np.ndarray,
    control_pred: np.ndarray,
) -> dict[str, float]:
    # 所有 improvement 都统一为正值代表 Correct 更好，便于解释置信区间。
    mae = np.mean(np.abs(labels - control_pred)) - np.mean(
        np.abs(labels - correct_pred)
    )
    corr = safe_corr(labels, correct_pred) - safe_corr(labels, control_pred)
    nonzero = labels != 0
    if np.any(nonzero):
        correct_acc = np.mean(
            (correct_pred[nonzero] > 0) == (labels[nonzero] > 0)
        )
        control_acc = np.mean(
            (control_pred[nonzero] > 0) == (labels[nonzero] > 0)
        )
        acc2 = float(correct_acc - control_acc)
    else:
        acc2 = 0.0
    return {"MAE": float(mae), "Corr": float(corr), "Non0_Acc2": acc2}


def bootstrap_pair(
    labels: np.ndarray,
    correct_pred: np.ndarray,
    control_pred: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, tuple[float, float, float, float, float]]:
    observed = metric_improvements(labels, correct_pred, control_pred)
    rng = np.random.default_rng(seed)
    distributions = {metric: np.empty(iterations) for metric in observed}
    sample_count = labels.shape[0]
    for iteration in range(iterations):
        indices = rng.integers(0, sample_count, size=sample_count)
        values = metric_improvements(
            labels[indices], correct_pred[indices], control_pred[indices]
        )
        for metric, value in values.items():
            distributions[metric][iteration] = value

    results = {}
    for metric, estimate in observed.items():
        distribution = distributions[metric]
        ci_low, ci_high = np.quantile(distribution, [0.025, 0.975])
        # 加一平滑避免有限次 bootstrap 给出不诚实的 p=0。
        p_less_equal_zero = (1 + np.count_nonzero(distribution <= 0)) / (
            iterations + 1
        )
        p_greater_equal_zero = (1 + np.count_nonzero(distribution >= 0)) / (
            iterations + 1
        )
        p_two_sided = min(1.0, 2 * min(p_less_equal_zero, p_greater_equal_zero))
        results[metric] = (
            estimate,
            float(ci_low),
            float(ci_high),
            float(p_less_equal_zero),
            float(p_two_sided),
        )
    return results


def main() -> None:
    args = parse_args()
    output_path = args.output or args.eval_root / "paired_bootstrap.tsv"
    rows = []
    for mode in args.modes:
        correct_path = latest_result(args.eval_root, "external", mode)
        correct = load_predictions(correct_path)
        for control_name in args.controls:
            control_path = latest_result(args.eval_root, control_name, mode)
            control = load_predictions(control_path)
            labels, correct_pred, control_pred = align_pair(correct, control)
            results = bootstrap_pair(
                labels,
                correct_pred,
                control_pred,
                iterations=args.iterations,
                seed=args.seed + mode,
            )
            for metric, values in results.items():
                estimate, ci_low, ci_high, p_one_sided, p_two_sided = values
                rows.append(
                    {
                        "mode": mode,
                        "correct": "external",
                        "control": control_name,
                        "metric": metric,
                        "n": len(labels),
                        "improvement": estimate,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "p_one_sided": p_one_sided,
                        "p_two_sided": p_two_sided,
                        "iterations": args.iterations,
                        "seed": args.seed + mode,
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"已写入 {len(rows)} 条 paired-bootstrap 结果：{output_path}")


if __name__ == "__main__":
    main()
