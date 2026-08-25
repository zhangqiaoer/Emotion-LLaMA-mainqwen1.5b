#!/usr/bin/env python3
"""在 MOSI train 上选择并拟合可靠性 gate，只在 validation 上报告最终指标。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_reliability_gate_cv import (
    CONDITIONS,
    apply_candidate_blend,
    apply_correction,
    fit_gate,
    fit_residual,
    gate_metrics,
    load_rows,
    paired_bootstrap,
    predict_gate,
    prepare_arrays,
    regression_metrics,
    select_blend_hyperparameters,
    select_hyperparameters,
    sha256,
    video_group,
    write_tsv,
)


def parse_mode_path(value: str) -> tuple[int, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("输入必须为 MODE=JSONL")
    mode_text, path_text = value.split("=", 1)
    path = Path(path_text).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"文件不存在：{path}")
    return int(mode_text), path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="append", type=parse_mode_path, required=True)
    parser.add_argument("--valid", action="append", type=parse_mode_path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=10000)
    return parser.parse_args()


def as_mode_dict(items: list[tuple[int, Path]], label: str) -> dict[int, Path]:
    result = {}
    for mode, path in items:
        if mode in result:
            raise ValueError(f"{label} 重复指定 mode{mode}")
        result[mode] = path
    return result


def fit_predict_residual(
    train_arrays: dict[str, np.ndarray],
    valid_arrays: dict[str, np.ndarray],
    params: dict[str, float],
    margin: float,
) -> dict[str, np.ndarray]:
    reliability = (
        np.abs(train_arrays["candidate"] - train_arrays["labels"]) + margin
        < np.abs(train_arrays["direct"] - train_arrays["labels"])
    ).astype(np.int64)
    residual_target = train_arrays["labels"] - train_arrays["direct"]
    gate = fit_gate(train_arrays["features"], reliability, params["gate_c"])
    residual = fit_residual(
        train_arrays["features"], residual_target, params["ridge_alpha"]
    )
    gate_probability = predict_gate(gate, valid_arrays["features"])
    raw_residual = residual.predict(valid_arrays["features"])
    prediction, correction = apply_correction(
        valid_arrays["direct"],
        gate_probability,
        raw_residual,
        params["gate_gamma"],
        params["shrinkage"],
        params["residual_clip"],
    )
    return {
        "prediction": prediction,
        "gate_probability": gate_probability,
        "correction": correction,
    }


def fit_predict_blend(
    train_arrays: dict[str, np.ndarray],
    valid_arrays: dict[str, np.ndarray],
    params: dict[str, float],
    margin: float,
) -> dict[str, np.ndarray]:
    reliability = (
        np.abs(train_arrays["candidate"] - train_arrays["labels"]) + margin
        < np.abs(train_arrays["direct"] - train_arrays["labels"])
    ).astype(np.int64)
    gate = fit_gate(train_arrays["features"], reliability, params["gate_c"])
    gate_probability = predict_gate(gate, valid_arrays["features"])
    prediction, correction = apply_candidate_blend(
        valid_arrays["direct"],
        valid_arrays["candidate"],
        gate_probability,
        params["threshold"],
        params["blend_alpha"],
    )
    return {
        "prediction": prediction,
        "gate_probability": gate_probability,
        "correction": correction,
    }


def main() -> None:
    args = parse_args()
    train_paths = as_mode_dict(args.train, "train")
    valid_paths = as_mode_dict(args.valid, "valid")
    if set(train_paths) != set(valid_paths):
        raise ValueError("train 与 valid 的 mode 集合必须一致")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    bootstrap_rows = []
    prediction_rows = []
    selected_parameters = {}

    for mode in sorted(train_paths):
        train_rows = load_rows(train_paths[mode], mode)
        valid_rows = load_rows(valid_paths[mode], mode)
        train_ids = {str(row["sample_id"]) for row in train_rows}
        valid_ids = {str(row["sample_id"]) for row in valid_rows}
        overlap = train_ids & valid_ids
        if overlap:
            raise ValueError(f"mode{mode} train/valid 样本泄漏：{len(overlap)} 条")

        condition_arrays = {}
        residual_outputs = {}
        blend_outputs = {}
        full_train_indices = np.arange(len(train_rows))
        for condition_index, condition in enumerate(CONDITIONS):
            train_arrays = prepare_arrays(
                train_rows, condition, args.seed + mode * 100 + condition_index
            )
            valid_arrays = prepare_arrays(
                valid_rows, condition, args.seed + mode * 100 + condition_index + 10000
            )
            residual_params = select_hyperparameters(
                train_arrays,
                full_train_indices,
                args.inner_folds,
                args.seed + mode * 1000,
                args.margin,
            )
            blend_params = select_blend_hyperparameters(
                train_arrays,
                full_train_indices,
                args.inner_folds,
                args.seed + mode * 1000,
                args.margin,
            )
            residual = fit_predict_residual(
                train_arrays, valid_arrays, residual_params, args.margin
            )
            blend = fit_predict_blend(
                train_arrays, valid_arrays, blend_params, args.margin
            )
            condition_arrays[condition] = valid_arrays
            residual_outputs[condition] = residual
            blend_outputs[condition] = blend
            selected_parameters[f"mode{mode}/{condition}/residual"] = residual_params
            selected_parameters[f"mode{mode}/{condition}/blend"] = blend_params

            for strategy, outputs in (("residual", residual), ("blend", blend)):
                summary_rows.append(
                    {
                        "mode": mode,
                        "method": f"gate_{condition}_{strategy}",
                        **regression_metrics(valid_arrays["labels"], outputs["prediction"]),
                        **gate_metrics(
                            valid_arrays["labels"],
                            valid_arrays["direct"],
                            valid_arrays["candidate"],
                            outputs["gate_probability"],
                            args.margin,
                        ),
                    }
                )

        correct = condition_arrays["correct"]
        labels = correct["labels"]
        direct = correct["direct"]
        candidate = correct["candidate"]
        oracle = np.where(
            np.abs(candidate - labels) < np.abs(direct - labels), candidate, direct
        )
        blank_gate = {
            key: ""
            for key in (
                "gate_target_rate",
                "gate_selected_rate",
                "gate_precision",
                "gate_recall",
                "gate_f1",
                "gate_auc",
                "gate_mean_probability",
            )
        }
        summary_rows.extend(
            [
                {"mode": mode, "method": "direct", **regression_metrics(labels, direct), **blank_gate},
                {"mode": mode, "method": "probe", **regression_metrics(labels, candidate), **blank_gate},
                {"mode": mode, "method": "oracle_switch", **regression_metrics(labels, oracle), **blank_gate},
            ]
        )

        for strategy_index, (strategy, outputs_by_condition) in enumerate(
            (("residual", residual_outputs), ("blend", blend_outputs))
        ):
            correct_prediction = outputs_by_condition["correct"]["prediction"]
            comparisons = {
                "direct": direct,
                f"gate_zero_{strategy}": outputs_by_condition["zero"]["prediction"],
                f"gate_shuffle_{strategy}": outputs_by_condition["shuffle"]["prediction"],
            }
            for comparison_index, (name, comparison) in enumerate(comparisons.items()):
                bootstrap_rows.append(
                    {
                        "mode": mode,
                        "first": f"gate_correct_{strategy}",
                        "second": name,
                        **paired_bootstrap(
                            labels,
                            correct_prediction,
                            comparison,
                            args.bootstrap,
                            args.seed + mode * 100 + strategy_index * 10 + comparison_index,
                        ),
                    }
                )

        for index, row in enumerate(valid_rows):
            result = {
                "sample_id": row["sample_id"],
                "video_group": video_group(str(row["sample_id"])),
                "missing_mode": mode,
                "sent_gt": float(labels[index]),
                "direct_pred": float(direct[index]),
                "probe_pred": float(candidate[index]),
            }
            for condition in CONDITIONS:
                for strategy, outputs_by_condition in (
                    ("residual", residual_outputs),
                    ("blend", blend_outputs),
                ):
                    outputs = outputs_by_condition[condition]
                    prefix = f"{condition}_{strategy}"
                    result[f"{prefix}_pred"] = float(outputs["prediction"][index])
                    result[f"{prefix}_gate"] = float(outputs["gate_probability"][index])
                    result[f"{prefix}_correction"] = float(outputs["correction"][index])
            prediction_rows.append(result)

    write_tsv(args.output_dir / "summary.tsv", summary_rows)
    write_tsv(args.output_dir / "paired_bootstrap.tsv", bootstrap_rows)
    with (args.output_dir / "validation_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in prediction_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output_dir / "selected_hyperparameters.json").open("w", encoding="utf-8") as handle:
        json.dump(selected_parameters, handle, ensure_ascii=False, indent=2)
    manifest = {
        "protocol": "train_to_validation",
        "inner_folds_on_train": args.inner_folds,
        "seed": args.seed,
        "margin": args.margin,
        "bootstrap": args.bootstrap,
        "train": {
            f"mode{mode}": {"path": str(path), "sha256": sha256(path)}
            for mode, path in train_paths.items()
        },
        "valid": {
            f"mode{mode}": {"path": str(path), "sha256": sha256(path)}
            for mode, path in valid_paths.items()
        },
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
