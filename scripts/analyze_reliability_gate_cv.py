#!/usr/bin/env python3
"""用分组嵌套交叉验证检验 TGRF 想象是否能安全修正 Direct 预测。"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


GATE_CS = (0.05, 0.5, 5.0)
RIDGE_ALPHAS = (1.0, 10.0, 100.0)
GATE_GAMMAS = (1.0, 2.0)
SHRINKAGES = (0.25, 0.5, 1.0)
RESIDUAL_CLIPS = (0.25, 0.5, 1.0)
BLEND_THRESHOLDS = (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)
BLEND_ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
CONDITIONS = ("correct", "zero", "shuffle")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="MODE=JSONL",
        help="可重复指定，例如 --input 2=/path/mode2.jsonl。",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=10000)
    return parser.parse_args()


def parse_inputs(items: list[str]) -> dict[int, Path]:
    paths: dict[int, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--input 必须是 MODE=JSONL，当前为 {item!r}")
        mode_text, path_text = item.split("=", 1)
        mode = int(mode_text)
        if mode in paths:
            raise ValueError(f"mode{mode} 被重复指定")
        path = Path(path_text).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[mode] = path
    return dict(sorted(paths.items()))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_group(sample_id: str) -> str:
    """MOSI 的 sample_id 最后一段是句子编号，其余部分作为视频组。"""
    head, separator, tail = sample_id.rpartition("_")
    return head if separator and tail.isdigit() else sample_id


def load_rows(path: Path, expected_mode: int) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            required = {
                "sample_id",
                "missing_mode",
                "sent_pred",
                "direct_sent_pred",
                "sent_gt",
            }
            missing = required.difference(row)
            if missing:
                raise KeyError(f"{path}:{line_number} 缺少字段 {sorted(missing)}")
            if int(row["missing_mode"]) != expected_mode:
                raise ValueError(
                    f"{path}:{line_number} 的 missing_mode={row['missing_mode']}，"
                    f"预期为 {expected_mode}"
                )
            rows.append(row)
    sample_ids = [str(row["sample_id"]) for row in rows]
    if not rows:
        raise ValueError(f"输入为空：{path}")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"发现重复 sample_id：{path}")
    return rows


def make_derangement(size: int, seed: int) -> np.ndarray:
    """Sattolo 算法产生无自配对的确定性错配。"""
    if size < 2:
        raise ValueError("错配控制至少需要两个样本")
    rng = np.random.default_rng(seed)
    permutation = np.arange(size)
    for index in range(size - 1, 0, -1):
        swap_index = int(rng.integers(0, index))
        permutation[index], permutation[swap_index] = (
            permutation[swap_index],
            permutation[index],
        )
    if np.any(permutation == np.arange(size)):
        raise AssertionError("Sattolo 错配出现自配对")
    return permutation


def prepare_arrays(rows: list[dict], condition: str, seed: int) -> dict[str, np.ndarray]:
    direct = np.asarray([row["direct_sent_pred"] for row in rows], dtype=np.float64)
    candidate = np.asarray([row["sent_pred"] for row in rows], dtype=np.float64)
    labels = np.asarray([row["sent_gt"] for row in rows], dtype=np.float64)
    descriptions = [str(row.get("generated", "")) for row in rows]
    # K 候选汇总文件可额外提供推理时可计算的不确定性和一致性特征；
    # 单候选旧文件没有这些字段时全部回退为 0，保持原实验完全兼容。
    extra_feature_names = (
        "candidate_std",
        "candidate_range",
        "mean_abs_direct_gap",
        "candidate_sign_agreement",
        "direct_sign_agreement",
        "semantic_consistency",
        "length_std",
        "placeholder_rate",
    )
    extra_features = {
        name: np.asarray([row.get(name, 0.0) for row in rows], dtype=np.float64)
        for name in extra_feature_names
    }

    if condition == "zero":
        candidate = np.zeros_like(candidate)
        descriptions = ["" for _ in descriptions]
        extra_features = {
            name: np.zeros_like(values) for name, values in extra_features.items()
        }
    elif condition == "shuffle":
        permutation = make_derangement(len(rows), seed)
        candidate = candidate[permutation]
        descriptions = [descriptions[index] for index in permutation]
        extra_features = {
            name: values[permutation] for name, values in extra_features.items()
        }
    elif condition != "correct":
        raise ValueError(condition)

    word_count = np.asarray([len(text.split()) for text in descriptions], dtype=np.float64)
    char_count = np.asarray([len(text) for text in descriptions], dtype=np.float64)
    placeholder = np.asarray(
        ["No reliable missing-modality description" in text or not text for text in descriptions],
        dtype=np.float64,
    )
    delta = direct - candidate
    # 只使用推理时可获得的低维可靠性特征，不读取标签或参考描述。
    features = np.column_stack(
        [
            direct,
            candidate,
            delta,
            np.abs(delta),
            direct * candidate,
            np.abs(direct),
            np.abs(candidate),
            direct**2,
            candidate**2,
            word_count / 100.0,
            char_count / 500.0,
            placeholder,
            (direct * candidate >= 0).astype(np.float64),
            *[extra_features[name] for name in extra_feature_names],
        ]
    )
    return {
        "direct": direct,
        "candidate": candidate,
        "labels": labels,
        "features": features,
        "groups": np.asarray([video_group(str(row["sample_id"])) for row in rows]),
    }


def build_group_kfold(groups: np.ndarray, requested: int, seed: int) -> GroupKFold:
    unique_groups = np.unique(groups)
    folds = min(requested, len(unique_groups))
    if folds < 2:
        raise ValueError("分组交叉验证至少需要两个不同视频")
    return GroupKFold(n_splits=folds, shuffle=True, random_state=seed)


def fit_gate(features: np.ndarray, targets: np.ndarray, c_value: float):
    classes = np.unique(targets)
    if len(classes) == 1:
        return float(classes[0])
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=2000,
            random_state=0,
        ),
    )
    model.fit(features, targets)
    return model


def predict_gate(model, features: np.ndarray) -> np.ndarray:
    if isinstance(model, float):
        return np.full(features.shape[0], model, dtype=np.float64)
    classes = model[-1].classes_
    probabilities = model.predict_proba(features)
    positive = np.flatnonzero(classes == 1)
    if len(positive) == 0:
        return np.zeros(features.shape[0], dtype=np.float64)
    return probabilities[:, int(positive[0])]


def fit_residual(features: np.ndarray, targets: np.ndarray, alpha: float):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(features, targets)
    return model


def apply_correction(
    direct: np.ndarray,
    gate_probability: np.ndarray,
    raw_residual: np.ndarray,
    gamma: float,
    shrinkage: float,
    residual_clip: float,
) -> tuple[np.ndarray, np.ndarray]:
    correction = (
        np.power(np.clip(gate_probability, 0.0, 1.0), gamma)
        * shrinkage
        * np.clip(raw_residual, -residual_clip, residual_clip)
    )
    return direct + correction, correction


def apply_candidate_blend(
    direct: np.ndarray,
    candidate: np.ndarray,
    gate_probability: np.ndarray,
    threshold: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """只在高置信样本上向候选分数移动，其他样本严格退回 Direct。"""
    selected = gate_probability >= threshold
    correction = selected * alpha * (candidate - direct)
    return direct + correction, correction


def select_hyperparameters(
    arrays: dict[str, np.ndarray],
    train_indices: np.ndarray,
    inner_folds: int,
    seed: int,
    margin: float,
) -> dict[str, float]:
    x_all = arrays["features"]
    d_all = arrays["direct"]
    c_all = arrays["candidate"]
    y_all = arrays["labels"]
    groups_all = arrays["groups"]
    splitter = build_group_kfold(groups_all[train_indices], inner_folds, seed)

    fold_cache = []
    local_indices = np.arange(len(train_indices))
    for inner_train_local, inner_valid_local in splitter.split(
        local_indices, groups=groups_all[train_indices]
    ):
        inner_train = train_indices[inner_train_local]
        inner_valid = train_indices[inner_valid_local]
        reliability = (
            np.abs(c_all[inner_train] - y_all[inner_train]) + margin
            < np.abs(d_all[inner_train] - y_all[inner_train])
        ).astype(np.int64)
        residual_target = y_all[inner_train] - d_all[inner_train]
        gate_predictions = {}
        residual_predictions = {}
        for c_value in GATE_CS:
            gate = fit_gate(x_all[inner_train], reliability, c_value)
            gate_predictions[c_value] = predict_gate(gate, x_all[inner_valid])
        for alpha in RIDGE_ALPHAS:
            residual = fit_residual(x_all[inner_train], residual_target, alpha)
            residual_predictions[alpha] = residual.predict(x_all[inner_valid])
        fold_cache.append(
            {
                "indices": inner_valid,
                "gate": gate_predictions,
                "residual": residual_predictions,
            }
        )

    best_key = None
    best_params = None
    for c_value, alpha, gamma, shrinkage, residual_clip in itertools.product(
        GATE_CS,
        RIDGE_ALPHAS,
        GATE_GAMMAS,
        SHRINKAGES,
        RESIDUAL_CLIPS,
    ):
        absolute_errors = []
        for cached in fold_cache:
            indices = cached["indices"]
            prediction, _ = apply_correction(
                d_all[indices],
                cached["gate"][c_value],
                cached["residual"][alpha],
                gamma,
                shrinkage,
                residual_clip,
            )
            absolute_errors.extend(np.abs(prediction - y_all[indices]).tolist())
        mae = float(np.mean(absolute_errors))
        # 同分时优先更保守的修正，减少小样本上的偶然改善。
        key = (mae, shrinkage, residual_clip, gamma, alpha, c_value)
        if best_key is None or key < best_key:
            best_key = key
            best_params = {
                "gate_c": c_value,
                "ridge_alpha": alpha,
                "gate_gamma": gamma,
                "shrinkage": shrinkage,
                "residual_clip": residual_clip,
                "inner_mae": mae,
            }
    assert best_params is not None
    return best_params


def select_blend_hyperparameters(
    arrays: dict[str, np.ndarray],
    train_indices: np.ndarray,
    inner_folds: int,
    seed: int,
    margin: float,
) -> dict[str, float]:
    x_all = arrays["features"]
    d_all = arrays["direct"]
    c_all = arrays["candidate"]
    y_all = arrays["labels"]
    groups_all = arrays["groups"]
    splitter = build_group_kfold(groups_all[train_indices], inner_folds, seed)

    fold_cache = []
    local_indices = np.arange(len(train_indices))
    for inner_train_local, inner_valid_local in splitter.split(
        local_indices, groups=groups_all[train_indices]
    ):
        inner_train = train_indices[inner_train_local]
        inner_valid = train_indices[inner_valid_local]
        reliability = (
            np.abs(c_all[inner_train] - y_all[inner_train]) + margin
            < np.abs(d_all[inner_train] - y_all[inner_train])
        ).astype(np.int64)
        gate_predictions = {}
        for c_value in GATE_CS:
            gate = fit_gate(x_all[inner_train], reliability, c_value)
            gate_predictions[c_value] = predict_gate(gate, x_all[inner_valid])
        fold_cache.append({"indices": inner_valid, "gate": gate_predictions})

    best_key = None
    best_params = None
    for c_value, threshold, alpha in itertools.product(
        GATE_CS, BLEND_THRESHOLDS, BLEND_ALPHAS
    ):
        absolute_errors = []
        selected_count = 0
        for cached in fold_cache:
            indices = cached["indices"]
            gate_probability = cached["gate"][c_value]
            prediction, _ = apply_candidate_blend(
                d_all[indices],
                c_all[indices],
                gate_probability,
                threshold,
                alpha,
            )
            selected_count += int(np.sum(gate_probability >= threshold))
            absolute_errors.extend(np.abs(prediction - y_all[indices]).tolist())
        mae = float(np.mean(absolute_errors))
        # 同分时优先更少启用想象、修正幅度更小的配置。
        key = (mae, selected_count, alpha, -threshold, c_value)
        if best_key is None or key < best_key:
            best_key = key
            best_params = {
                "gate_c": c_value,
                "threshold": threshold,
                "blend_alpha": alpha,
                "inner_mae": mae,
                "inner_selected": selected_count,
            }
    assert best_params is not None
    return best_params


def cross_validated_predictions(
    arrays: dict[str, np.ndarray],
    folds: int,
    inner_folds: int,
    seed: int,
    margin: float,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    x = arrays["features"]
    direct = arrays["direct"]
    candidate = arrays["candidate"]
    labels = arrays["labels"]
    groups = arrays["groups"]
    sample_indices = np.arange(len(labels))
    splitter = build_group_kfold(groups, folds, seed)

    predictions = np.full(len(labels), np.nan, dtype=np.float64)
    gate_probabilities = np.full(len(labels), np.nan, dtype=np.float64)
    corrections = np.full(len(labels), np.nan, dtype=np.float64)
    outer_fold_ids = np.full(len(labels), -1, dtype=np.int64)
    selected = []

    for fold_id, (train_indices, valid_indices) in enumerate(
        splitter.split(sample_indices, groups=groups)
    ):
        params = select_hyperparameters(
            arrays,
            train_indices,
            inner_folds,
            seed + 1009 * (fold_id + 1),
            margin,
        )
        reliability = (
            np.abs(candidate[train_indices] - labels[train_indices]) + margin
            < np.abs(direct[train_indices] - labels[train_indices])
        ).astype(np.int64)
        residual_target = labels[train_indices] - direct[train_indices]
        gate = fit_gate(x[train_indices], reliability, params["gate_c"])
        residual = fit_residual(
            x[train_indices], residual_target, params["ridge_alpha"]
        )
        gate_probability = predict_gate(gate, x[valid_indices])
        raw_residual = residual.predict(x[valid_indices])
        prediction, correction = apply_correction(
            direct[valid_indices],
            gate_probability,
            raw_residual,
            params["gate_gamma"],
            params["shrinkage"],
            params["residual_clip"],
        )
        predictions[valid_indices] = prediction
        gate_probabilities[valid_indices] = gate_probability
        corrections[valid_indices] = correction
        outer_fold_ids[valid_indices] = fold_id
        selected.append({"outer_fold": fold_id, **params})

    if np.isnan(predictions).any() or np.any(outer_fold_ids < 0):
        raise AssertionError("外层交叉验证没有覆盖全部样本")
    return (
        {
            "prediction": predictions,
            "gate_probability": gate_probabilities,
            "correction": corrections,
            "outer_fold": outer_fold_ids,
        },
        selected,
    )


def cross_validated_blend_predictions(
    arrays: dict[str, np.ndarray],
    folds: int,
    inner_folds: int,
    seed: int,
    margin: float,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    x = arrays["features"]
    direct = arrays["direct"]
    candidate = arrays["candidate"]
    labels = arrays["labels"]
    groups = arrays["groups"]
    sample_indices = np.arange(len(labels))
    splitter = build_group_kfold(groups, folds, seed)

    predictions = np.full(len(labels), np.nan, dtype=np.float64)
    gate_probabilities = np.full(len(labels), np.nan, dtype=np.float64)
    corrections = np.full(len(labels), np.nan, dtype=np.float64)
    outer_fold_ids = np.full(len(labels), -1, dtype=np.int64)
    selected = []

    for fold_id, (train_indices, valid_indices) in enumerate(
        splitter.split(sample_indices, groups=groups)
    ):
        params = select_blend_hyperparameters(
            arrays,
            train_indices,
            inner_folds,
            seed + 1009 * (fold_id + 1),
            margin,
        )
        reliability = (
            np.abs(candidate[train_indices] - labels[train_indices]) + margin
            < np.abs(direct[train_indices] - labels[train_indices])
        ).astype(np.int64)
        gate = fit_gate(x[train_indices], reliability, params["gate_c"])
        gate_probability = predict_gate(gate, x[valid_indices])
        prediction, correction = apply_candidate_blend(
            direct[valid_indices],
            candidate[valid_indices],
            gate_probability,
            params["threshold"],
            params["blend_alpha"],
        )
        predictions[valid_indices] = prediction
        gate_probabilities[valid_indices] = gate_probability
        corrections[valid_indices] = correction
        outer_fold_ids[valid_indices] = fold_id
        selected.append({"outer_fold": fold_id, **params})

    if np.isnan(predictions).any() or np.any(outer_fold_ids < 0):
        raise AssertionError("外层候选融合交叉验证没有覆盖全部样本")
    return (
        {
            "prediction": predictions,
            "gate_probability": gate_probabilities,
            "correction": corrections,
            "outer_fold": outer_fold_ids,
        },
        selected,
    )


def regression_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    mae = float(np.mean(np.abs(predictions - labels)))
    if np.std(labels) == 0 or np.std(predictions) == 0:
        corr = 0.0
    else:
        corr = float(np.corrcoef(labels, predictions)[0, 1])
    nonzero = labels != 0
    binary_labels = labels[nonzero] > 0
    binary_predictions = predictions[nonzero] > 0
    acc2 = float(np.mean(binary_labels == binary_predictions))
    f1 = float(f1_score(binary_labels, binary_predictions, average="weighted"))
    return {"MAE": mae, "Corr": corr, "Non0_Acc2": acc2, "Non0_F1": f1}


def gate_metrics(
    labels: np.ndarray,
    direct: np.ndarray,
    candidate: np.ndarray,
    probabilities: np.ndarray,
    margin: float,
) -> dict[str, float]:
    targets = (
        np.abs(candidate - labels) + margin < np.abs(direct - labels)
    ).astype(np.int64)
    selected = probabilities >= 0.5
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets,
        selected,
        average="binary",
        zero_division=0,
    )
    auc = float(roc_auc_score(targets, probabilities)) if len(np.unique(targets)) == 2 else 0.5
    return {
        "gate_target_rate": float(np.mean(targets)),
        "gate_selected_rate": float(np.mean(selected)),
        "gate_precision": float(precision),
        "gate_recall": float(recall),
        "gate_f1": float(f1),
        "gate_auc": auc,
        "gate_mean_probability": float(np.mean(probabilities)),
    }


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_bootstrap(
    labels: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    repetitions: int,
    seed: int,
) -> dict[str, float]:
    """正的 Corr 差和负的 MAE 差都表示 first 更好。"""
    rng = np.random.default_rng(seed)
    size = len(labels)
    mae_differences = np.empty(repetitions, dtype=np.float64)
    corr_differences = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        sampled = rng.integers(0, size, size=size)
        y = labels[sampled]
        a = first[sampled]
        b = second[sampled]
        mae_differences[index] = np.mean(np.abs(a - y)) - np.mean(np.abs(b - y))
        corr_a = 0.0 if np.std(a) == 0 else np.corrcoef(y, a)[0, 1]
        corr_b = 0.0 if np.std(b) == 0 else np.corrcoef(y, b)[0, 1]
        corr_differences[index] = corr_a - corr_b
    mae_low, mae_high = percentile_interval(mae_differences)
    corr_low, corr_high = percentile_interval(corr_differences)
    return {
        "delta_MAE": float(np.mean(np.abs(first - labels)) - np.mean(np.abs(second - labels))),
        "delta_MAE_CI_low": mae_low,
        "delta_MAE_CI_high": mae_high,
        "delta_Corr": regression_metrics(labels, first)["Corr"]
        - regression_metrics(labels, second)["Corr"],
        "delta_Corr_CI_low": corr_low,
        "delta_Corr_CI_high": corr_high,
    }


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"拒绝写入空表：{path}")
    columns = list(rows[0])
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            handle.write("\t".join(str(row.get(column, "")) for column in columns) + "\n")


def main() -> None:
    args = parse_args()
    inputs = parse_inputs(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = {mode: load_rows(path, mode) for mode, path in inputs.items()}
    reference_ids = [row["sample_id"] for row in next(iter(all_rows.values()))]
    reference_labels = [float(row["sent_gt"]) for row in next(iter(all_rows.values()))]
    for mode, rows in all_rows.items():
        if [row["sample_id"] for row in rows] != reference_ids:
            raise ValueError(f"mode{mode} 的 sample_id 顺序或集合不一致")
        if not np.allclose([float(row["sent_gt"]) for row in rows], reference_labels):
            raise ValueError(f"mode{mode} 的标签与其他模式不一致")

    summary_rows = []
    bootstrap_rows = []
    prediction_rows = []
    selected_hyperparameters = {}

    for mode, rows in all_rows.items():
        residual_outputs = {}
        blend_outputs = {}
        condition_arrays = {}
        for condition_index, condition in enumerate(CONDITIONS):
            arrays = prepare_arrays(rows, condition, args.seed + mode * 100 + condition_index)
            residual, residual_selected = cross_validated_predictions(
                arrays,
                args.folds,
                args.inner_folds,
                # 三种内容条件共用完全相同的外层与内层视频分组。
                args.seed + mode * 1000,
                args.margin,
            )
            blend, blend_selected = cross_validated_blend_predictions(
                arrays,
                args.folds,
                args.inner_folds,
                args.seed + mode * 1000,
                args.margin,
            )
            condition_arrays[condition] = arrays
            residual_outputs[condition] = residual
            blend_outputs[condition] = blend
            selected_hyperparameters[f"mode{mode}/{condition}/residual"] = residual_selected
            selected_hyperparameters[f"mode{mode}/{condition}/blend"] = blend_selected
            for strategy, outputs in (("residual", residual), ("blend", blend)):
                metrics = regression_metrics(arrays["labels"], outputs["prediction"])
                reliability = gate_metrics(
                    arrays["labels"],
                    arrays["direct"],
                    arrays["candidate"],
                    outputs["gate_probability"],
                    args.margin,
                )
                summary_rows.append(
                    {
                        "mode": mode,
                        "method": f"gate_{condition}_{strategy}",
                        **metrics,
                        **reliability,
                    }
                )

        correct_arrays = condition_arrays["correct"]
        labels = correct_arrays["labels"]
        direct = correct_arrays["direct"]
        candidate = correct_arrays["candidate"]
        direct_metrics = regression_metrics(labels, direct)
        candidate_metrics = regression_metrics(labels, candidate)
        oracle = np.where(np.abs(candidate - labels) < np.abs(direct - labels), candidate, direct)
        oracle_metrics = regression_metrics(labels, oracle)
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
                {"mode": mode, "method": "direct", **direct_metrics, **blank_gate},
                {"mode": mode, "method": "probe", **candidate_metrics, **blank_gate},
                {"mode": mode, "method": "oracle_switch", **oracle_metrics, **blank_gate},
            ]
        )

        for strategy_index, (strategy, outputs_by_condition) in enumerate(
            (("residual", residual_outputs), ("blend", blend_outputs))
        ):
            comparisons = {
                "direct": direct,
                f"gate_zero_{strategy}": outputs_by_condition["zero"]["prediction"],
                f"gate_shuffle_{strategy}": outputs_by_condition["shuffle"]["prediction"],
            }
            correct_prediction = outputs_by_condition["correct"]["prediction"]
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
                            args.seed
                            + mode * 100
                            + strategy_index * 10
                            + comparison_index,
                        ),
                    }
                )

        for index, row in enumerate(rows):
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
                    result[f"{prefix}_outer_fold"] = int(outputs["outer_fold"][index])
            prediction_rows.append(result)

    write_tsv(args.output_dir / "summary.tsv", summary_rows)
    write_tsv(args.output_dir / "paired_bootstrap.tsv", bootstrap_rows)
    with (args.output_dir / "cross_validated_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in prediction_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output_dir / "selected_hyperparameters.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(selected_hyperparameters, handle, ensure_ascii=False, indent=2)
    manifest = {
        "protocol": "grouped_nested_cross_validation",
        "folds": args.folds,
        "inner_folds": args.inner_folds,
        "seed": args.seed,
        "margin": args.margin,
        "bootstrap": args.bootstrap,
        "inputs": {
            f"mode{mode}": {"path": str(path), "sha256": sha256(path)}
            for mode, path in inputs.items()
        },
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
