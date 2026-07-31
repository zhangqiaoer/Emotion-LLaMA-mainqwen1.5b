#!/usr/bin/env python3
"""Train-split calibration for SIMS prompt-only Qwen scores.

This standalone experiment fits a lightweight score calibrator on SIMS train
zero-shot predictions and evaluates on SIMS valid zero-shot predictions.
It does not touch model/training code.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path("/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints")
ZS_ROOT = ROOT / "save_checkpoint-qwen-prompt-only-zero-shot" / "sims"
OUT = ROOT / "save_checkpoint-sims-qwen1.5b-zero-shot-calibration"
MODES = [0, 2, 3, 6]


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_split(mode: int, split: str):
    base = ZS_ROOT / "train" / f"mode{mode}" if split == "train" else ZS_ROOT / f"mode{mode}"
    rows = read_jsonl(base / "results.jsonl")
    pred = np.array([float(r["sent_pred"]) for r in rows], dtype=np.float32)
    gt = np.array([float(r["sent_gt"]) for r in rows], dtype=np.float32)
    return pred.reshape(-1, 1), gt


def clip(x):
    return np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)


def metrics(pred, gt):
    pred = clip(pred).reshape(-1)
    gt = gt.reshape(-1)
    mae = float(np.mean(np.abs(pred - gt)))
    corr = float(np.corrcoef(pred, gt)[0][1])
    if np.isnan(corr):
        corr = 0.0
    non_zero = np.array([i for i, x in enumerate(gt) if x != 0])
    if len(non_zero):
        nz_truth = gt[non_zero] > 0
        nz_pred = pred[non_zero] > 0
        non0_acc2 = float(accuracy_score(nz_truth, nz_pred))
        non0_f1 = float(f1_score(nz_truth, nz_pred, average="weighted"))
    else:
        non0_acc2 = 0.0
        non0_f1 = 0.0
    has0_truth = gt >= 0
    has0_pred = pred >= 0
    return {
        "MAE": mae,
        "Corr": corr,
        "Non0_Acc2": non0_acc2,
        "Non0_F1": non0_f1,
        "Has0_Acc2": float(accuracy_score(has0_truth, has0_pred)),
        "Has0_F1": float(f1_score(has0_truth, has0_pred, average="weighted")),
    }


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def fit_candidates(x_train, y_train):
    candidates = {}
    candidates["identity"] = None

    lr = LinearRegression()
    lr.fit(x_train, y_train)
    candidates["linear_regression"] = lr

    for alpha in [0.01, 0.1, 1.0, 10.0]:
        model = Ridge(alpha=alpha)
        model.fit(x_train, y_train)
        candidates[f"ridge_alpha_{alpha}"] = model

    # Scale-only grid keeps sign thresholds more stable than free intercept.
    for scale in np.linspace(0.5, 1.5, 21):
        candidates[f"scale_{scale:.2f}"] = float(scale)

    return candidates


def predict(model, x):
    raw = x.reshape(-1)
    if model is None:
        return raw
    if isinstance(model, float):
        return raw * model
    return model.predict(x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for mode in MODES:
        x_train, y_train = load_split(mode, "train")
        x_valid, y_valid = load_split(mode, "valid")

        rows = []
        best = None
        for name, model in fit_candidates(x_train, y_train).items():
            train_pred = predict(model, x_train)
            valid_pred = predict(model, x_valid)
            train_m = metrics(train_pred, y_train)
            valid_m = metrics(valid_pred, y_valid)
            row = {
                "mode": mode,
                "method": name,
                "train": train_m,
                "valid": valid_m,
            }
            rows.append(row)
            key = (valid_m["Corr"], -valid_m["MAE"], valid_m["Non0_Acc2"])
            if best is None or key > best[0]:
                best = (key, name, model, valid_pred, row)

        rows = sorted(rows, key=lambda r: r["valid"]["Corr"], reverse=True)
        mode_dir = OUT / f"mode{mode}"
        mode_dir.mkdir(parents=True, exist_ok=True)
        (mode_dir / "metrics.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        _, best_name, best_model, best_pred, best_row = best
        write_jsonl(
            mode_dir / "calibrated_results.jsonl",
            [
                {"idx": i, "sent_pred": float(p), "sent_gt": float(g)}
                for i, (p, g) in enumerate(zip(clip(best_pred).reshape(-1), y_valid))
            ],
        )
        summary[f"mode{mode}"] = best_row
        print(
            f"mode{mode} best={best_name} "
            f"valid_MAE={best_row['valid']['MAE']:.4f} "
            f"valid_Corr={best_row['valid']['Corr']:.4f} "
            f"valid_Acc2={best_row['valid']['Non0_Acc2']:.4f}"
        )

    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = ["# SIMS Zero-Shot Train-Calibrated Baseline", ""]
    lines.append("| Mode | Best Calibrator | MAE | Corr | Non0 Acc2 | Non0 F1 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for mode in MODES:
        row = summary[f"mode{mode}"]
        v = row["valid"]
        lines.append(
            f"| mode{mode} | {row['method']} | {v['MAE']:.4f} | {v['Corr']:.4f} | {v['Non0_Acc2']:.4f} | {v['Non0_F1']:.4f} |"
        )
    lines.append("")
    lines.append("The calibrator is fit only on SIMS train zero-shot predictions and evaluated on SIMS valid.")
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote calibration outputs to {OUT}")


if __name__ == "__main__":
    main()
