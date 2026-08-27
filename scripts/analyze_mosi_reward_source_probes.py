#!/usr/bin/env python3
"""汇总 MOSI reward-stage 描述探针，并进行样本级配对 bootstrap。"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np


METHODS = ("sft", "standard_grpo", "tgrf")
BASELINES = ("sft", "standard_grpo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 validation Corr 选择各方法 best epoch，比较 TGRF 与两个训练阶段对照。"
    )
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--modes", type=int, nargs="+", default=[2, 3, 6])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        help="需要汇总的 reward-source probe 方法名称。",
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=list(BASELINES),
        help="与完整 TGRF 做配对检验的方法名称。",
    )
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_valid_rows(log_path: Path) -> list[dict]:
    rows = []
    with log_path.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
            if isinstance(row, dict) and "valid_Corr" in row:
                rows.append(row)
    if not rows:
        raise ValueError(f"日志中没有 validation 指标：{log_path}")
    return rows


def select_best_result(
    checkpoint_root: Path, method: str, mode: int
) -> tuple[Path, dict]:
    mode_root = (
        checkpoint_root
        / f"save_checkpoint-mosi-qwen1.5b-reward-source-probe-{method}"
        / f"mode{mode}"
    )
    candidates = []
    for run_dir in mode_root.glob("20*"):
        log_path = run_dir / "log.txt"
        checkpoint = run_dir / "checkpoint_best.pth"
        if not log_path.is_file() or not checkpoint.is_file():
            continue
        best_row = max(read_valid_rows(log_path), key=lambda row: float(row["valid_Corr"]))
        candidates.append(
            (float(best_row["valid_Corr"]), checkpoint.stat().st_mtime, run_dir, best_row)
        )
    if not candidates:
        raise FileNotFoundError(f"没有可用的 validation-best 运行：{mode_root}")

    _, _, run_dir, best_row = max(candidates, key=lambda item: (item[0], item[1]))
    best_epoch = int(best_row["valid_best_epoch"])
    pattern = str(run_dir / "result" / f"sample_results_valid_epoch{best_epoch}_*.jsonl")
    result_files = [Path(path) for path in glob.glob(pattern)]
    if not result_files:
        raise FileNotFoundError(f"没有 best epoch 逐样本预测：{pattern}")
    result_path = max(result_files, key=lambda path: path.stat().st_mtime)
    return result_path, best_row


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
    tgrf: dict[str, tuple[float, float]],
    baseline: dict[str, tuple[float, float]],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    # 严格使用同一批 sample_id 和标签，保留配对检验的统计效率。
    if set(tgrf) != set(baseline):
        diff = sorted(set(tgrf).symmetric_difference(baseline))[:5]
        raise ValueError(f"两种方法的 sample_id 集合不同，示例：{diff}")
    sample_ids = sorted(tgrf)
    labels = np.asarray([tgrf[key][0] for key in sample_ids], dtype=np.float64)
    baseline_labels = np.asarray(
        [baseline[key][0] for key in sample_ids], dtype=np.float64
    )
    if not np.array_equal(labels, baseline_labels):
        raise ValueError("两种方法的标签不一致")
    tgrf_pred = np.asarray([tgrf[key][1] for key in sample_ids], dtype=np.float64)
    baseline_pred = np.asarray(
        [baseline[key][1] for key in sample_ids], dtype=np.float64
    )
    return sample_ids, labels, tgrf_pred, baseline_pred


def safe_corr(labels: np.ndarray, predictions: np.ndarray) -> float:
    if np.std(labels) == 0 or np.std(predictions) == 0:
        return 0.0
    return float(np.corrcoef(labels, predictions)[0, 1])


def nonzero_binary_metrics(
    labels: np.ndarray, predictions: np.ndarray
) -> tuple[float, float]:
    mask = labels != 0
    if not np.any(mask):
        return 0.0, 0.0
    truth = labels[mask] > 0
    pred = predictions[mask] > 0
    accuracy = float(np.mean(truth == pred))
    weighted_f1 = 0.0
    for label_value in (False, True):
        support = int(np.count_nonzero(truth == label_value))
        if support == 0:
            continue
        tp = int(np.count_nonzero((truth == label_value) & (pred == label_value)))
        fp = int(np.count_nonzero((truth != label_value) & (pred == label_value)))
        fn = int(np.count_nonzero((truth == label_value) & (pred != label_value)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        weighted_f1 += support / truth.size * f1
    return accuracy, float(weighted_f1)


def metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    acc2, f1 = nonzero_binary_metrics(labels, predictions)
    return {
        "MAE": float(np.mean(np.abs(labels - predictions))),
        "Corr": safe_corr(labels, predictions),
        "Non0_Acc2": acc2,
        "Non0_F1": f1,
    }


def improvements(
    labels: np.ndarray, tgrf_pred: np.ndarray, baseline_pred: np.ndarray
) -> dict[str, float]:
    tgrf_values = metrics(labels, tgrf_pred)
    baseline_values = metrics(labels, baseline_pred)
    # 统一定义为正值代表 TGRF 更好：MAE 取反向差，其余指标取正向差。
    return {
        "MAE": baseline_values["MAE"] - tgrf_values["MAE"],
        "Corr": tgrf_values["Corr"] - baseline_values["Corr"],
        "Non0_Acc2": tgrf_values["Non0_Acc2"] - baseline_values["Non0_Acc2"],
        "Non0_F1": tgrf_values["Non0_F1"] - baseline_values["Non0_F1"],
    }


def summarize_distribution(
    observed: dict[str, float], distributions: dict[str, np.ndarray], iterations: int
) -> dict[str, tuple[float, float, float, float, float]]:
    output = {}
    for metric, estimate in observed.items():
        values = distributions[metric]
        ci_low, ci_high = np.quantile(values, [0.025, 0.975])
        p_le_zero = (1 + np.count_nonzero(values <= 0)) / (iterations + 1)
        p_ge_zero = (1 + np.count_nonzero(values >= 0)) / (iterations + 1)
        p_two_sided = min(1.0, 2 * min(p_le_zero, p_ge_zero))
        output[metric] = (
            estimate,
            float(ci_low),
            float(ci_high),
            float(p_le_zero),
            float(p_two_sided),
        )
    return output


def bootstrap_single_mode(
    labels: np.ndarray,
    tgrf_pred: np.ndarray,
    baseline_pred: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, tuple[float, float, float, float, float]]:
    observed = improvements(labels, tgrf_pred, baseline_pred)
    distributions = {metric: np.empty(iterations) for metric in observed}
    rng = np.random.default_rng(seed)
    for iteration in range(iterations):
        indices = rng.integers(0, labels.size, size=labels.size)
        values = improvements(labels[indices], tgrf_pred[indices], baseline_pred[indices])
        for metric, value in values.items():
            distributions[metric][iteration] = value
    return summarize_distribution(observed, distributions, iterations)


def bootstrap_macro(
    aligned_modes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    iterations: int,
    seed: int,
) -> dict[str, tuple[float, float, float, float, float]]:
    # 各模式是同一批 utterance；每次对 sample index 统一重采样，
    # 再对模式指标取宏平均，避免把三个模式误当成独立样本。
    sample_count = aligned_modes[0][0].size
    if any(labels.size != sample_count for labels, _, _ in aligned_modes):
        raise ValueError("三个模式样本数不一致，无法进行统一重采样")
    observed_parts = [improvements(*arrays) for arrays in aligned_modes]
    observed = {
        metric: float(np.mean([part[metric] for part in observed_parts]))
        for metric in observed_parts[0]
    }
    distributions = {metric: np.empty(iterations) for metric in observed}
    rng = np.random.default_rng(seed)
    for iteration in range(iterations):
        indices = rng.integers(0, sample_count, size=sample_count)
        parts = [
            improvements(labels[indices], tgrf[indices], baseline[indices])
            for labels, tgrf, baseline in aligned_modes
        ]
        for metric in observed:
            distributions[metric][iteration] = np.mean(
                [part[metric] for part in parts]
            )
    return summarize_distribution(observed, distributions, iterations)


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    predictions: dict[tuple[str, int], dict[str, tuple[float, float]]] = {}
    summary_rows = []
    # 方法列表可由命令行扩展到 reward 分量消融，默认行为不变。
    if "tgrf" not in args.methods:
        raise ValueError("--methods 必须包含 tgrf，它是配对差异的正式方法。")
    unknown_baselines = sorted(set(args.baselines) - set(args.methods))
    if unknown_baselines:
        raise ValueError(f"--baselines 中存在未汇总的方法：{unknown_baselines}")

    for method in args.methods:
        for mode in args.modes:
            result_path, log_row = select_best_result(args.checkpoint_root, method, mode)
            records = load_predictions(result_path)
            predictions[(method, mode)] = records
            labels = np.asarray([value[0] for value in records.values()], dtype=np.float64)
            preds = np.asarray([value[1] for value in records.values()], dtype=np.float64)
            values = metrics(labels, preds)
            summary_rows.append(
                {
                    "method": method,
                    "mode": mode,
                    "best_epoch": int(log_row["valid_best_epoch"]),
                    "n": len(records),
                    **values,
                    "result_path": str(result_path),
                }
            )

    bootstrap_rows = []
    for baseline_index, baseline_name in enumerate(args.baselines):
        aligned_modes = []
        reference_ids = None
        for mode in args.modes:
            sample_ids, labels, tgrf_pred, baseline_pred = align_pair(
                predictions[("tgrf", mode)], predictions[(baseline_name, mode)]
            )
            if reference_ids is None:
                reference_ids = sample_ids
            elif sample_ids != reference_ids:
                raise ValueError("不同缺失模式的 sample_id 顺序不一致")
            aligned_modes.append((labels, tgrf_pred, baseline_pred))
            results = bootstrap_single_mode(
                labels,
                tgrf_pred,
                baseline_pred,
                iterations=args.iterations,
                seed=args.seed + baseline_index * 100 + mode,
            )
            for metric, values in results.items():
                estimate, ci_low, ci_high, p_one_sided, p_two_sided = values
                bootstrap_rows.append(
                    {
                        "mode": f"m{mode}",
                        "method": "tgrf",
                        "baseline": baseline_name,
                        "metric": metric,
                        "n": len(labels),
                        "improvement": estimate,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "p_one_sided": p_one_sided,
                        "p_two_sided": p_two_sided,
                        "iterations": args.iterations,
                    }
                )

        macro_results = bootstrap_macro(
            aligned_modes,
            iterations=args.iterations,
            seed=args.seed + baseline_index * 100 + 50,
        )
        for metric, values in macro_results.items():
            estimate, ci_low, ci_high, p_one_sided, p_two_sided = values
            bootstrap_rows.append(
                {
                    "mode": "macro_m2_m3_m6",
                    "method": "tgrf",
                    "baseline": baseline_name,
                    "metric": metric,
                    "n": aligned_modes[0][0].size,
                    "improvement": estimate,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "p_one_sided": p_one_sided,
                    "p_two_sided": p_two_sided,
                    "iterations": args.iterations,
                }
            )

    write_tsv(args.output_dir / "summary.tsv", summary_rows)
    write_tsv(args.output_dir / "paired_bootstrap.tsv", bootstrap_rows)
    print(f"已写入 {len(summary_rows)} 条指标和 {len(bootstrap_rows)} 条 bootstrap 结果：{args.output_dir}")


if __name__ == "__main__":
    main()
