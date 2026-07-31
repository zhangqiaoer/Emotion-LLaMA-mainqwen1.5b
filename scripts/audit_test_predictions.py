#!/usr/bin/env python3
"""Audit generated sentiment-score predictions from paper test runs."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np


SCORE_RE = re.compile(r"\[Sentiment Score\]:\s*(-?\d+\.?\d*)")
FIELDS = [
    "dataset",
    "method",
    "mode",
    "n",
    "parse_rate",
    "zero_rate",
    "pred_mean",
    "pred_std",
    "pred_unique",
    "pred_min",
    "pred_max",
    "Corr",
    "MAE",
    "head_Corr",
    "head_MAE",
    "stored_parse_mismatch",
    "source",
]


def safe_corr(pred: np.ndarray, target: np.ndarray) -> float:
    if len(pred) < 2 or pred.std() == 0 or target.std() == 0:
        return 0.0
    value = float(np.corrcoef(pred, target)[0, 1])
    return 0.0 if np.isnan(value) else value


def latest_result(root: Path, dataset: str, method: str, mode: int) -> Path | None:
    pattern = root / dataset / method / f"mode{mode}" / "*" / "result" / "results_*.json"
    candidates = [Path(p) for p in glob.glob(str(pattern))]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def audit(path: Path, dataset: str, method: str, mode: int) -> dict[str, object]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]

    pred = np.asarray([float(row["sent_pred"]) for row in rows], dtype=np.float64)
    target = np.asarray([float(row["sent_gt"]) for row in rows], dtype=np.float64)
    head = np.asarray([float(row["sent_head_pred"]) for row in rows], dtype=np.float64)

    parsed = []
    mismatch = 0
    for row in rows:
        match = SCORE_RE.search(str(row.get("generated", "")))
        if match:
            value = float(match.group(1))
            parsed.append(value)
            mismatch += int(abs(value - float(row["sent_pred"])) > 1e-6)

    return {
        "dataset": dataset,
        "method": method,
        "mode": mode,
        "n": len(rows),
        "parse_rate": len(parsed) / len(rows),
        "zero_rate": float(np.mean(pred == 0)),
        "pred_mean": float(pred.mean()),
        "pred_std": float(pred.std()),
        "pred_unique": len(np.unique(np.round(pred, 4))),
        "pred_min": float(pred.min()),
        "pred_max": float(pred.max()),
        "Corr": safe_corr(pred, target),
        "MAE": float(np.mean(np.abs(pred - target))),
        "head_Corr": safe_corr(head, target),
        "head_MAE": float(np.mean(np.abs(head - target))),
        "stored_parse_mismatch": mismatch,
        "source": str(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            "/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/"
            "paper_test_eval"
        ),
    )
    parser.add_argument("--datasets", nargs="+", default=["mosi", "mosei", "sims"])
    parser.add_argument("--methods", nargs="+", default=["direct", "spi_sft", "tgrf"])
    parser.add_argument("--modes", nargs="+", type=int, default=list(range(7)))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    records = []
    for dataset in args.datasets:
        for method in args.methods:
            for mode in args.modes:
                result = latest_result(args.root, dataset, method, mode)
                if result is not None:
                    records.append(audit(result, dataset, method, mode))

    output_handle = args.output.open("w", newline="", encoding="utf-8") if args.output else None
    handle = output_handle or __import__("sys").stdout
    try:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for record in records:
            formatted = {
                key: f"{value:.4f}" if isinstance(value, float) else value
                for key, value in record.items()
            }
            writer.writerow(formatted)
    finally:
        if output_handle:
            output_handle.close()


if __name__ == "__main__":
    main()
