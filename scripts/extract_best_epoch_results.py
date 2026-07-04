#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_run_dir(path):
    path = Path(path)
    if (path / "log.txt").exists() and (path / "result").is_dir():
        return path

    candidates = [
        p for p in path.iterdir()
        if p.is_dir() and (p / "log.txt").exists() and (p / "result").is_dir()
    ]
    if not candidates:
        raise FileNotFoundError(f"No run directory found under {path}")
    return sorted(candidates, key=lambda p: p.name)[-1]


def find_results_file(run_dir):
    files = sorted((run_dir / "result").glob("results_*.json"))
    if not files:
        raise FileNotFoundError(f"No results_*.json found under {run_dir / 'result'}")
    return files[-1]


def parse_best_epoch(log_path):
    best_epoch = None
    valid_rows = 0
    pattern = re.compile(r'"valid_best_epoch":\s*([0-9]+)')
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if '"valid_' in line:
                valid_rows += 1
            match = pattern.search(line)
            if match:
                best_epoch = int(match.group(1))
    if best_epoch is None:
        raise ValueError(f"Could not find valid_best_epoch in {log_path}")
    return best_epoch, valid_rows


def main():
    parser = argparse.ArgumentParser(
        description="Extract one best-epoch validation block from appended results_*.json."
    )
    parser.add_argument("run_or_mode_dir", help="Run dir with log.txt, or a mode dir containing timestamp run dirs.")
    parser.add_argument(
        "--valid-json",
        default="/home/zy/mywork/cmumosi-process/valid/valid.json",
        help="Validation JSON file used to determine block size.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output jsonl path. Defaults to <run_dir>/result/best_epoch_results.jsonl.",
    )
    parser.add_argument(
        "--epoch-base",
        choices=["zero", "one"],
        default="zero",
        help="Epoch numbering in log. Current runner logs valid_best_epoch as zero-based.",
    )
    args = parser.parse_args()

    run_dir = find_run_dir(args.run_or_mode_dir)
    log_path = run_dir / "log.txt"
    results_path = find_results_file(run_dir)
    valid_rows = json.load(open(args.valid_json, "r", encoding="utf-8"))
    valid_n = len(valid_rows)

    best_epoch, logged_valid_rows = parse_best_epoch(log_path)
    block_idx = best_epoch if args.epoch_base == "zero" else best_epoch - 1
    if block_idx < 0:
        raise ValueError(f"Invalid block index {block_idx} from best_epoch={best_epoch}")

    rows = read_jsonl(results_path)
    start = block_idx * valid_n
    end = start + valid_n
    if end > len(rows):
        raise ValueError(
            f"Best epoch block [{start}:{end}] exceeds results length {len(rows)}. "
            f"valid_n={valid_n}, best_epoch={best_epoch}. Try --epoch-base one if needed."
        )
    block = rows[start:end]

    out_path = Path(args.output) if args.output else run_dir / "result" / "best_epoch_results.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for item in block:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"run_dir: {run_dir}")
    print(f"results: {results_path}")
    print(f"valid_n: {valid_n}")
    print(f"best_epoch: {best_epoch} ({args.epoch_base}-based)")
    print(f"slice: [{start}:{end}]")
    print(f"total_result_rows: {len(rows)}")
    print(f"logged_valid_rows: {logged_valid_rows}")
    print(f"output: {out_path}")


if __name__ == "__main__":
    main()
