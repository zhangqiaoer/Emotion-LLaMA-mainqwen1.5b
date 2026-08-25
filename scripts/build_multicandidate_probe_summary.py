#!/usr/bin/env python3
"""把同一模式的 K 份描述探针结果汇总为可靠性门控输入。"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np


TOKEN_PATTERN = re.compile(r"[a-z0-9']+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=int, required=True)
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-candidates", type=int, default=4)
    parser.add_argument(
        "--min-diverse-sample-rate",
        type=float,
        default=0.5,
        help="至少包含两个不同描述的样本比例下限；不足时拒绝输出伪多候选结果。",
    )
    parser.add_argument(
        "--max-direct-score-range",
        type=float,
        default=0.01,
        help="独立 GPU 进程间冻结 Direct 分数允许的最大浮点范围。",
    )
    return parser.parse_args()


def load_by_id(path: Path, expected_mode: int) -> dict[str, dict]:
    records = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id", ""))
            if not sample_id:
                raise ValueError(f"{path}:{line_number} 缺少 sample_id")
            if sample_id in records:
                raise ValueError(f"{path} 出现重复 sample_id={sample_id}")
            if int(row["missing_mode"]) != expected_mode:
                raise ValueError(
                    f"{path}:{line_number} missing_mode={row['missing_mode']}，"
                    f"预期为 {expected_mode}"
                )
            records[sample_id] = row
    if not records:
        raise ValueError(f"输入为空：{path}")
    return records


def token_set(text: str) -> set[str]:
    return set(TOKEN_PATTERN.findall(text.lower()))


def mean_pairwise_jaccard(texts: list[str]) -> float:
    similarities = []
    for first, second in itertools.combinations(texts, 2):
        first_tokens = token_set(first)
        second_tokens = token_set(second)
        union = first_tokens | second_tokens
        similarities.append(
            len(first_tokens & second_tokens) / len(union) if union else 1.0
        )
    return float(np.mean(similarities)) if similarities else 1.0


def main() -> None:
    args = parse_args()
    if len(args.input) != args.expected_candidates:
        raise ValueError(
            f"需要 {args.expected_candidates} 份候选结果，实际为 {len(args.input)}"
        )
    paths = [path.expanduser().resolve() for path in args.input]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    candidates = [load_by_id(path, args.mode) for path in paths]
    sample_ids = sorted(candidates[0])
    for index, records in enumerate(candidates[1:], start=1):
        if set(records) != set(sample_ids):
            raise ValueError(f"候选 {index} 的样本集合与候选 0 不一致")

    output_rows = []
    diverse_sample_count = 0
    for sample_id in sample_ids:
        rows = [records[sample_id] for records in candidates]
        labels = np.asarray([row["sent_gt"] for row in rows], dtype=np.float64)
        direct_scores = np.asarray(
            [row["direct_sent_pred"] for row in rows], dtype=np.float64
        )
        if not np.allclose(labels, labels[0]):
            raise ValueError(f"{sample_id} 的候选标签不一致：{labels.tolist()}")
        direct_score_range = float(np.max(direct_scores) - np.min(direct_scores))
        # 四个 probe 在独立 GPU 进程中运行，可能出现毫量级数值漂移；超阈值才视为资产错配。
        if direct_score_range > args.max_direct_score_range:
            raise ValueError(
                f"{sample_id} 的冻结 Direct 分数范围 {direct_score_range:.6f} "
                f"超过阈值 {args.max_direct_score_range:.6f}：{direct_scores.tolist()}"
            )
        scores = np.asarray([row["sent_pred"] for row in rows], dtype=np.float64)
        descriptions = [str(row.get("generated", "")).strip() for row in rows]
        unique_description_count = len(set(descriptions))
        if unique_description_count >= 2:
            diverse_sample_count += 1
        lengths = np.asarray([len(text.split()) for text in descriptions], dtype=np.float64)
        placeholders = np.asarray(
            [
                (not text) or "No reliable missing-modality description" in text
                for text in descriptions
            ],
            dtype=np.float64,
        )
        signs = np.sign(scores)
        positive_rate = float(np.mean(signs > 0))
        negative_rate = float(np.mean(signs < 0))
        zero_rate = float(np.mean(signs == 0))
        direct_score = float(np.mean(direct_scores))
        direct_sign = np.sign(direct_score)

        output_rows.append(
            {
                "sample_id": sample_id,
                "missing_mode": args.mode,
                "sent_gt": float(labels[0]),
                # 使用四次冻结 Direct 的均值抵消独立进程的微小浮点漂移。
                "direct_sent_pred": direct_score,
                "direct_score_range": direct_score_range,
                # 均值是门控候选分数；方差和文本一致性决定是否值得使用它。
                "sent_pred": float(np.mean(scores)),
                "generated": "\n\n".join(
                    f"[Candidate {index + 1}]\n{text}"
                    for index, text in enumerate(descriptions)
                ),
                "candidate_std": float(np.std(scores)),
                "candidate_range": float(np.max(scores) - np.min(scores)),
                "mean_abs_direct_gap": float(
                    np.mean(np.abs(scores - direct_score))
                ),
                "candidate_sign_agreement": max(
                    positive_rate, negative_rate, zero_rate
                ),
                "direct_sign_agreement": float(np.mean(signs == direct_sign)),
                "semantic_consistency": mean_pairwise_jaccard(descriptions),
                "length_std": float(np.std(lengths)),
                "placeholder_rate": float(np.mean(placeholders)),
                "candidate_scores": scores.tolist(),
                "candidate_descriptions": descriptions,
                "candidate_files": [str(path) for path in paths],
                "unique_description_count": unique_description_count,
            }
        )

    # 多候选可靠性依赖候选分歧；解码退化为重复文本时，拒绝生成误导性的门控结果。
    diverse_sample_rate = diverse_sample_count / len(output_rows)
    if diverse_sample_rate < args.min_diverse_sample_rate:
        raise ValueError(
            f"候选多样性不足：仅 {diverse_sample_rate:.1%} 的样本包含不同描述，"
            f"低于阈值 {args.min_diverse_sample_rate:.1%}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "mode": args.mode,
                "candidates": len(paths),
                "samples": len(output_rows),
                "diverse_sample_rate": diverse_sample_rate,
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
