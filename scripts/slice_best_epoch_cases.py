#!/usr/bin/env python3
"""Slice best-epoch validation generations and select case-study examples.

This script is intentionally standalone. It does not import or modify the
training code. It reads an existing checkpoint run directory containing:

  log.txt
  result/results_<run_id>.json

The result file is JSONL despite the .json suffix: validation results are
appended once per epoch. The script finds the best validation epoch from
log.txt, slices the corresponding valid-size block, and writes:

  best_epoch_results.jsonl
  case_success.jsonl
  case_failure.jsonl
  case_summary.md
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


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
                raise ValueError(f"{path}:{line_no} is not valid JSONL") from exc
    return rows


def find_result_file(run_dir: Path) -> Path:
    result_dir = run_dir / "result"
    candidates = sorted(result_dir.glob("results_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No results_*.json found under {result_dir}")
    if len(candidates) > 1:
        candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def parse_best_epoch(log_path: Path) -> int:
    best_epoch = None
    best_metric = None
    valid_best_epoch = None

    metric_re = re.compile(r'"valid_agg_metrics"\s*:\s*(-?\d+(?:\.\d+)?)')
    best_epoch_re = re.compile(r'"valid_best_epoch"\s*:\s*(\d+)')

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            metric_match = metric_re.search(line)
            epoch_match = best_epoch_re.search(line)
            if epoch_match:
                valid_best_epoch = int(epoch_match.group(1))
            if metric_match:
                metric = float(metric_match.group(1))
                if best_metric is None or metric > best_metric:
                    best_metric = metric
                    if epoch_match:
                        best_epoch = int(epoch_match.group(1))

    if valid_best_epoch is not None:
        return valid_best_epoch
    if best_epoch is not None:
        return best_epoch
    raise ValueError(f"Could not parse valid_best_epoch from {log_path}")


def error_value(row: dict[str, Any]) -> float:
    return abs(float(row.get("sent_pred", 0.0)) - float(row.get("sent_gt", 0.0)))


def sign_ok(row: dict[str, Any]) -> bool:
    pred = float(row.get("sent_pred", 0.0))
    gt = float(row.get("sent_gt", 0.0))
    return (pred >= 0 and gt >= 0) or (pred < 0 and gt < 0)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compact_text(text: str, max_chars: int = 420) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def write_summary(path: Path, label: str, best_epoch: int, rows: list[dict[str, Any]], success: list[dict[str, Any]], failure: list[dict[str, Any]]) -> None:
    def block(title: str, data: list[dict[str, Any]]) -> list[str]:
        lines = [f"## {title}", ""]
        for i, row in enumerate(data, 1):
            lines.extend(
                [
                    f"### {i}. abs_error={error_value(row):.4f}, pred={row.get('sent_pred')}, gt={row.get('sent_gt')}",
                    "",
                    f"**Generated:** {compact_text(row.get('generated', ''))}",
                    "",
                    f"**GT:** {compact_text(row.get('gt_text', ''))}",
                    "",
                ]
            )
        return lines

    lines = [
        f"# {label} Best-Epoch Case Slice",
        "",
        f"- Best epoch: {best_epoch}",
        f"- Rows: {len(rows)}",
        "",
    ]
    lines.extend(block("Success Cases", success))
    lines.extend(block("Failure Cases", failure))
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--valid-size", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--num-cases", type=int, default=8)
    args = parser.parse_args()

    run_dir = args.run_dir
    log_path = run_dir / "log.txt"
    if not log_path.exists():
        raise FileNotFoundError(log_path)

    result_file = find_result_file(run_dir)
    all_rows = read_jsonl(result_file)
    best_epoch = parse_best_epoch(log_path)

    if args.valid_size is None:
        num_epochs = best_epoch + 1
        if len(all_rows) % num_epochs != 0:
            raise ValueError(
                f"Cannot infer valid size: {len(all_rows)} rows is not divisible by {num_epochs} epochs"
            )
        valid_size = len(all_rows) // num_epochs
    else:
        valid_size = args.valid_size

    start = best_epoch * valid_size
    end = start + valid_size
    if end > len(all_rows):
        raise ValueError(
            f"Best epoch slice [{start}:{end}] exceeds {len(all_rows)} rows. "
            f"Check valid-size={valid_size} and best_epoch={best_epoch}."
        )
    rows = all_rows[start:end]

    output_dir = args.output_dir or (run_dir / "result" / "case_slice")
    output_dir.mkdir(parents=True, exist_ok=True)

    success_pool = [row for row in rows if sign_ok(row)]
    failure_pool = [row for row in rows if not sign_ok(row)]
    success = sorted(success_pool, key=error_value)[: args.num_cases]
    failure = sorted(failure_pool or rows, key=error_value, reverse=True)[: args.num_cases]

    write_jsonl(output_dir / "best_epoch_results.jsonl", rows)
    write_jsonl(output_dir / "case_success.jsonl", success)
    write_jsonl(output_dir / "case_failure.jsonl", failure)
    write_summary(output_dir / "case_summary.md", args.label, best_epoch, rows, success, failure)

    print(json.dumps({
        "label": args.label,
        "run_dir": str(run_dir),
        "result_file": str(result_file),
        "best_epoch": best_epoch,
        "valid_size": valid_size,
        "rows_total": len(all_rows),
        "rows_sliced": len(rows),
        "output_dir": str(output_dir),
        "success_cases": len(success),
        "failure_cases": len(failure),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
