#!/usr/bin/env python3
"""审计并汇总 MOSI reward-source 描述探针的多随机种子结果。"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_mosi_reward_source_probes import (
    align_pair,
    load_predictions,
    metrics,
    read_valid_rows,
    write_tsv,
)


METHODS = ("sft", "standard_grpo", "tgrf")
BASELINES = ("sft", "standard_grpo")
METRICS = ("MAE", "Corr", "Non0_Acc2", "Non0_F1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 validation Corr 选择各 seed best epoch，并计算 mean±std 与排序稳定性。"
    )
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modes", type=int, nargs="+", default=[2, 3, 6])
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--baselines", nargs="+", default=list(BASELINES))
    parser.add_argument(
        "--seed-spec",
        nargs="+",
        default=["42=", "111=seed111-fixed", "1111=seed1111-fixed"],
        help="格式为 seed=目录后缀；seed42 的正式目录无后缀，因此写作 42=。",
    )
    return parser.parse_args()


def parse_seed_specs(values: list[str]) -> list[tuple[int, str]]:
    specs = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"非法 --seed-spec：{value!r}")
        seed_text, suffix = value.split("=", 1)
        specs.append((int(seed_text), suffix.strip()))
    if len({seed for seed, _ in specs}) != len(specs):
        raise ValueError("--seed-spec 中存在重复 seed")
    return specs


def method_root(checkpoint_root: Path, method: str, suffix: str) -> Path:
    name = f"save_checkpoint-mosi-qwen1.5b-reward-source-probe-{method}"
    if suffix:
        name = f"{name}-{suffix}"
    return checkpoint_root / name


def select_best_result(root: Path, mode: int) -> tuple[Path, dict]:
    candidates = []
    for run_dir in (root / f"mode{mode}").glob("20*"):
        log_path = run_dir / "log.txt"
        checkpoint = run_dir / "checkpoint_best.pth"
        if not log_path.is_file() or not checkpoint.is_file():
            continue
        best_row = max(read_valid_rows(log_path), key=lambda row: float(row["valid_Corr"]))
        candidates.append(
            (float(best_row["valid_Corr"]), checkpoint.stat().st_mtime, run_dir, best_row)
        )
    if not candidates:
        raise FileNotFoundError(f"没有 validation-best checkpoint：{root}/mode{mode}")

    _, _, run_dir, best_row = max(candidates, key=lambda item: (item[0], item[1]))
    best_epoch = int(best_row["valid_best_epoch"])
    result_files = list(
        (run_dir / "result").glob(f"sample_results_valid_epoch{best_epoch}_*.jsonl")
    )
    if not result_files:
        raise FileNotFoundError(f"缺少 best epoch 逐样本预测：{run_dir}, epoch={best_epoch}")
    return max(result_files, key=lambda path: path.stat().st_mtime), best_row


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def improvement(metric: str, tgrf_value: float, baseline_value: float) -> float:
    # 统一为正值代表 TGRF 更好；MAE 越低越好，其余指标越高越好。
    if metric == "MAE":
        return baseline_value - tgrf_value
    return tgrf_value - baseline_value


def population_std(values: list[float]) -> float:
    # 与 TFR-Net/MPLMM 三随机种子主表统一使用总体标准差（ddof=0）。
    return float(np.std(values, ddof=0)) if len(values) > 1 else 0.0


def main() -> None:
    args = parse_args()
    seed_specs = parse_seed_specs(args.seed_spec)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    predictions = {}
    metric_rows = []
    hash_rows = []
    reference_by_mode = {}

    for seed, suffix in seed_specs:
        for method in args.methods:
            root = method_root(args.checkpoint_root, method, suffix)
            for mode in args.modes:
                result_path, log_row = select_best_result(root, mode)
                records = load_predictions(result_path)
                predictions[(seed, method, mode)] = records

                # 所有方法和 seed 必须使用同一 validation 样本与标签。
                sample_ids = sorted(records)
                labels = np.asarray([records[key][0] for key in sample_ids])
                if mode not in reference_by_mode:
                    reference_by_mode[mode] = (sample_ids, labels)
                else:
                    ref_ids, ref_labels = reference_by_mode[mode]
                    if sample_ids != ref_ids or not np.array_equal(labels, ref_labels):
                        raise ValueError(f"seed={seed}, method={method}, mode={mode} 样本或标签不一致")

                preds = np.asarray([records[key][1] for key in sample_ids])
                values = metrics(labels, preds)
                digest = sha256(result_path)
                metric_rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "mode": f"m{mode}",
                        "best_epoch": int(log_row["valid_best_epoch"]),
                        "n": len(records),
                        **values,
                        "sha256": digest,
                        "result_path": str(result_path),
                    }
                )
                hash_rows.append(
                    {
                        "method": method,
                        "mode": f"m{mode}",
                        "seed": seed,
                        "sha256": digest,
                        "result_path": str(result_path),
                    }
                )

    # 同一方法/模式三个 seed 的预测若哈希重复，说明随机性仍未真正生效。
    for method in args.methods:
        for mode in args.modes:
            digests = [
                row["sha256"]
                for row in hash_rows
                if row["method"] == method and row["mode"] == f"m{mode}"
            ]
            if len(set(digests)) != len(digests):
                raise RuntimeError(f"预测哈希重复：method={method}, mode=m{mode}, hashes={digests}")

    mean_std_rows = []
    macro_rows = []
    for method in args.methods:
        for mode in args.modes:
            selected = [
                row
                for row in metric_rows
                if row["method"] == method and row["mode"] == f"m{mode}"
            ]
            for metric in METRICS:
                values = [float(row[metric]) for row in selected]
                mean_std_rows.append(
                    {
                        "method": method,
                        "mode": f"m{mode}",
                        "metric": metric,
                        "mean": float(np.mean(values)),
                        "std": population_std(values),
                        "min": min(values),
                        "max": max(values),
                        "seeds": len(values),
                    }
                )

        for seed, _ in seed_specs:
            selected = [
                row for row in metric_rows if row["method"] == method and row["seed"] == seed
            ]
            macro_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    **{
                        metric: float(np.mean([float(row[metric]) for row in selected]))
                        for metric in METRICS
                    },
                }
            )

        selected_macro = [row for row in macro_rows if row["method"] == method]
        for metric in METRICS:
            values = [float(row[metric]) for row in selected_macro]
            mean_std_rows.append(
                {
                    "method": method,
                    "mode": "macro_m2_m3_m6",
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "std": population_std(values),
                    "min": min(values),
                    "max": max(values),
                    "seeds": len(values),
                }
            )

    difference_rows = []
    for baseline in args.baselines:
        for seed, _ in seed_specs:
            mode_differences = defaultdict(list)
            for mode in args.modes:
                _, labels, tgrf_pred, baseline_pred = align_pair(
                    predictions[(seed, "tgrf", mode)],
                    predictions[(seed, baseline, mode)],
                )
                tgrf_values = metrics(labels, tgrf_pred)
                baseline_values = metrics(labels, baseline_pred)
                for metric in METRICS:
                    value = improvement(metric, tgrf_values[metric], baseline_values[metric])
                    mode_differences[metric].append(value)
                    difference_rows.append(
                        {
                            "baseline": baseline,
                            "seed": seed,
                            "mode": f"m{mode}",
                            "metric": metric,
                            "improvement": value,
                        }
                    )
            for metric, values in mode_differences.items():
                difference_rows.append(
                    {
                        "baseline": baseline,
                        "seed": seed,
                        "mode": "macro_m2_m3_m6",
                        "metric": metric,
                        "improvement": float(np.mean(values)),
                    }
                )

    stability_rows = []
    for baseline in args.baselines:
        for mode in [*(f"m{mode}" for mode in args.modes), "macro_m2_m3_m6"]:
            for metric in METRICS:
                values = [
                    float(row["improvement"])
                    for row in difference_rows
                    if row["baseline"] == baseline
                    and row["mode"] == mode
                    and row["metric"] == metric
                ]
                tolerance = 1e-12
                stability_rows.append(
                    {
                        "baseline": baseline,
                        "mode": mode,
                        "metric": metric,
                        "mean_improvement": float(np.mean(values)),
                        "std_improvement": population_std(values),
                        "wins": sum(value > tolerance for value in values),
                        "ties": sum(abs(value) <= tolerance for value in values),
                        "losses": sum(value < -tolerance for value in values),
                        "seeds": len(values),
                    }
                )

    write_tsv(args.output_dir / "hash_audit.tsv", hash_rows)
    write_tsv(args.output_dir / "seed_metrics.tsv", metric_rows)
    write_tsv(args.output_dir / "seed_macro.tsv", macro_rows)
    write_tsv(args.output_dir / "mean_std.tsv", mean_std_rows)
    write_tsv(args.output_dir / "pairwise_seed_differences.tsv", difference_rows)
    write_tsv(args.output_dir / "ranking_stability.tsv", stability_rows)
    print(
        f"多 seed 审计通过：{len(hash_rows)} 个预测文件哈希均按方法/模式分离；"
        f"结果写入 {args.output_dir}"
    )


if __name__ == "__main__":
    main()
