#!/usr/bin/env python3
"""汇总 MOSI m2 温度扫描的候选多样性、格式合规率和文本异常率。"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np


TOKEN_PATTERN = re.compile(r"[a-z0-9']+")
JOB_PATTERN = re.compile(r"temp(?P<temperature>\d+p\d+)_seed(?P<seed>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_job(path: Path) -> dict[str, str]:
    result_files = list(path.glob("*/result/sample_results_valid_*.jsonl"))
    if len(result_files) != 1:
        raise ValueError(f"{path} validation 结果文件数量异常：{len(result_files)}")
    rows = {}
    with result_files[0].open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[str(row["sample_id"])] = str(row.get("generated", "")).strip()
    return rows


def jaccard(first: str, second: str) -> float:
    first_tokens = set(TOKEN_PATTERN.findall(first.lower()))
    second_tokens = set(TOKEN_PATTERN.findall(second.lower()))
    union = first_tokens | second_tokens
    return len(first_tokens & second_tokens) / len(union) if union else 1.0


def main() -> None:
    args = parse_args()
    groups: dict[float, list[tuple[int, dict[str, str]]]] = {}
    for path in sorted(args.root.iterdir()):
        match = JOB_PATTERN.fullmatch(path.name)
        if not match or not (path / ".done").is_file():
            continue
        temperature = float(match.group("temperature").replace("p", "."))
        seed = int(match.group("seed"))
        groups.setdefault(temperature, []).append((seed, load_job(path)))

    output_rows = []
    for temperature, jobs in sorted(groups.items()):
        if len(jobs) != 2:
            raise ValueError(f"temperature={temperature} 需要两个 seed，实际为 {len(jobs)}")
        jobs.sort(key=lambda item: item[0])
        common_ids = sorted(set(jobs[0][1]) & set(jobs[1][1]))
        if not common_ids:
            raise ValueError(f"temperature={temperature} 没有共同样本")
        pairs = [(jobs[0][1][sample_id], jobs[1][1][sample_id]) for sample_id in common_ids]
        all_texts = list(itertools.chain.from_iterable(pairs))
        lengths = np.asarray([len(text.split()) for text in all_texts], dtype=np.float64)
        output_rows.append(
            {
                "temperature": temperature,
                "seeds": ",".join(str(seed) for seed, _ in jobs),
                "samples": len(common_ids),
                "diverse_sample_rate": float(np.mean([first != second for first, second in pairs])),
                "pairwise_jaccard": float(np.mean([jaccard(first, second) for first, second in pairs])),
                "expected_prefix_rate": float(np.mean([bool(re.match(r"^\[Audio Description\]\s*:", text)) for text in all_texts])),
                "visual_leak_rate": float(np.mean(["[Visual" in text for text in all_texts])),
                "sentiment_leak_rate": float(np.mean(["[Sentiment" in text for text in all_texts])),
                "placeholder_rate": float(np.mean(["No reliable missing-modality description" in text for text in all_texts])),
                "length_mean": float(np.mean(lengths)),
                "length_p95": float(np.percentile(lengths, 95)),
            }
        )

    if not output_rows:
        raise ValueError(f"没有发现完整温度扫描结果：{args.root}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(output_rows[0])
    with args.output.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in output_rows:
            handle.write("\t".join(str(row[column]) for column in columns) + "\n")
    print(json.dumps(output_rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
