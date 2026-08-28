#!/usr/bin/env python3
"""比较 SFT、Standard GRPO 与 TGRF 的 MOSI 缺失模态描述质量。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from bert_score import score as bert_score
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer


METHODS = ("sft", "standard_grpo", "tgrf")
BASELINES = ("sft", "standard_grpo")
MODE_FIELDS = {
    2: ("audio",),
    3: ("visual",),
    6: ("audio", "visual"),
}
FIELD_MARKERS = {
    "audio": "Audio Description",
    "visual": "Visual Description",
}
PLACEHOLDER_PATTERNS = (
    "missing - infer from available modalities",
    "missing modality",
    "not provided",
    "not available",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="在相同 validation 样本上比较三种 reward-stage 描述来源。"
    )
    parser.add_argument("--mapping-root", type=Path, required=True)
    parser.add_argument("--reference-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--baselines", nargs="+", default=list(BASELINES))
    parser.add_argument("--modes", type=int, nargs="+", default=[2, 3, 6])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_reference(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    records = {}
    for row in rows:
        sample_id = str(row["id"])
        records[sample_id] = {
            "utterance": str(row.get("utterance", "")),
            "audio": str(row.get("audio_description", "")),
            "visual": str(row.get("video_description", "")),
            "sentiment": float(row["label"]["sentiment_score"]),
        }
    return records


def load_mapping(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    mapping = payload.get("mapping", payload)
    output = {}
    for sample_id, value in mapping.items():
        if isinstance(value, dict):
            if value.get("split") not in {None, "valid"}:
                continue
            description = value.get("description", "")
        else:
            description = value
        output[str(sample_id)] = str(description)
    return output


def normalize_generated(value: str) -> str:
    # 部分模型先生成了有效内容，末尾又复述 prompt 占位符；只删除占位符，
    # 不能因为整段包含 "Missing" 就抹掉前面的真实描述。
    text = re.sub(
        r"\[\s*Missing\s*-\s*Infer\s+from\s+available\s+modalities\s*\]",
        " ",
        value,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+", " ", text.strip())
    normalized = text.lower().strip(" []:.-")
    if not text or normalized in PLACEHOLDER_PATTERNS:
        return ""
    return text


def extract_fields(text: str) -> tuple[dict[str, str], list[str]]:
    marker_pattern = re.compile(
        r"\[(Audio Description|Visual Description|Sentiment Score)\]\s*:",
        flags=re.IGNORECASE,
    )
    matches = list(marker_pattern.finditer(text))
    fields = {}
    markers = []
    for index, match in enumerate(matches):
        marker = match.group(1).lower()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        value = normalize_generated(text[match.end() : end])
        if marker == "audio description":
            # 重复字段属于格式错误，但内容评测保留第一个有效答案，避免后续
            # 空占位符或附加解释覆盖已经生成的描述。
            if value and not fields.get("audio"):
                fields["audio"] = value
            markers.append("audio")
        elif marker == "visual description":
            if value and not fields.get("visual"):
                fields["visual"] = value
            markers.append("visual")
        else:
            markers.append("sentiment")
    return fields, markers


def sentence_metrics(candidate: str, reference: str) -> tuple[float, float]:
    if not candidate or not reference:
        return 0.0, 0.0
    smoothie = SmoothingFunction().method1
    bleu = sentence_bleu(
        [reference.split()], candidate.split(), smoothing_function=smoothie
    )
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True).score(
        reference, candidate
    )["rougeL"].fmeasure
    return float(bleu), float(rouge)


def bootstrap(values: np.ndarray, iterations: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    distribution = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        indices = rng.integers(0, values.size, size=values.size)
        distribution[iteration] = float(np.mean(values[indices]))
    low, high = np.quantile(distribution, [0.025, 0.975])
    p_le_zero = (1 + np.count_nonzero(distribution <= 0)) / (iterations + 1)
    p_ge_zero = (1 + np.count_nonzero(distribution >= 0)) / (iterations + 1)
    return {
        "improvement": float(np.mean(values)),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_two_sided": min(1.0, 2 * min(p_le_zero, p_ge_zero)),
    }


def main() -> None:
    args = parse_args()
    references = load_reference(args.reference_json)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_descriptions = {}
    field_rows = []
    bert_candidates = []
    bert_references = []
    bert_indices = []

    for method in args.methods:
        for mode in args.modes:
            required_fields = MODE_FIELDS[mode]
            mapping_path = args.mapping_root / method / f"mode{mode}_train_valid.json"
            mapping = load_mapping(mapping_path)
            if set(mapping) != set(references):
                missing = sorted(set(references).symmetric_difference(mapping))[:5]
                raise ValueError(
                    f"{method}/m{mode} validation sample_id 不一致，示例：{missing}"
                )
            for sample_id in sorted(references):
                full_text = mapping[sample_id]
                raw_descriptions[(method, mode, sample_id)] = full_text
                parsed, markers = extract_fields(full_text)
                exact_format = markers == list(required_fields)
                for field in required_fields:
                    candidate = parsed.get(field, "")
                    reference = references[sample_id][field]
                    bleu, rouge = sentence_metrics(candidate, reference)
                    row = {
                        "method": method,
                        "mode": f"m{mode}",
                        "sample_id": sample_id,
                        "field": field,
                        "parsed": int(bool(candidate)),
                        "exact_format": int(exact_format),
                        "candidate_tokens": len(candidate.split()),
                        "reference_tokens": len(reference.split()),
                        "BLEU": bleu,
                        "ROUGE_L": rouge,
                        "BERTScore": 0.0,
                    }
                    field_rows.append(row)
                    if candidate and reference:
                        bert_indices.append(len(field_rows) - 1)
                        bert_candidates.append(candidate)
                        bert_references.append(reference)

    # 所有方法和模式合并为一次离线 BERTScore 前向，避免反复加载 RoBERTa-large。
    _, _, bert_f1 = bert_score(
        bert_candidates,
        bert_references,
        lang="en",
        rescale_with_baseline=True,
        verbose=True,
        batch_size=args.batch_size,
        device=args.device,
    )
    for row_index, value in zip(bert_indices, bert_f1.cpu().numpy().tolist()):
        field_rows[row_index]["BERTScore"] = float(value)

    by_sample = defaultdict(list)
    for row in field_rows:
        key = (row["method"], row["mode"], row["sample_id"])
        by_sample[key].append(row)

    sample_rows = []
    sample_scores = {}
    for (method, mode, sample_id), rows in sorted(by_sample.items()):
        aggregate = {
            metric: float(np.mean([float(row[metric]) for row in rows]))
            for metric in ("BLEU", "ROUGE_L", "BERTScore")
        }
        sample_scores[(method, mode, sample_id)] = aggregate
        sample_rows.append(
            {
                "method": method,
                "mode": mode,
                "sample_id": sample_id,
                "sentiment": references[sample_id]["sentiment"],
                "complete": int(all(int(row["parsed"]) for row in rows)),
                "exact_format": int(all(int(row["exact_format"]) for row in rows)),
                **aggregate,
            }
        )

    summary_rows = []
    for method in args.methods:
        for mode in args.modes:
            mode_name = f"m{mode}"
            selected_samples = [
                row
                for row in sample_rows
                if row["method"] == method and row["mode"] == mode_name
            ]
            selected_fields = [
                row
                for row in field_rows
                if row["method"] == method and row["mode"] == mode_name
            ]
            parsed_fields = [row for row in selected_fields if int(row["parsed"])]
            summary_rows.append(
                {
                    "method": method,
                    "mode": mode_name,
                    "samples": len(selected_samples),
                    "required_fields": len(MODE_FIELDS[mode]),
                    "complete_rate": float(np.mean([row["complete"] for row in selected_samples])),
                    "exact_format_rate": float(
                        np.mean([row["exact_format"] for row in selected_samples])
                    ),
                    "candidate_tokens": float(
                        np.mean([row["candidate_tokens"] for row in selected_fields])
                    ),
                    "BLEU": float(np.mean([row["BLEU"] for row in selected_samples])),
                    "ROUGE_L": float(np.mean([row["ROUGE_L"] for row in selected_samples])),
                    "BERTScore": float(
                        np.mean([row["BERTScore"] for row in selected_samples])
                    ),
                    "conditional_BLEU": float(
                        np.mean([row["BLEU"] for row in parsed_fields])
                    ),
                    "conditional_ROUGE_L": float(
                        np.mean([row["ROUGE_L"] for row in parsed_fields])
                    ),
                    "conditional_BERTScore": float(
                        np.mean([row["BERTScore"] for row in parsed_fields])
                    ),
                }
            )

    bootstrap_rows = []
    validation_ids = sorted(references)
    for baseline_index, baseline in enumerate(args.baselines):
        macro_differences = defaultdict(list)
        for mode in args.modes:
            mode_name = f"m{mode}"
            for metric_index, metric in enumerate(("BLEU", "ROUGE_L", "BERTScore")):
                differences = np.asarray(
                    [
                        sample_scores[("tgrf", mode_name, sample_id)][metric]
                        - sample_scores[(baseline, mode_name, sample_id)][metric]
                        for sample_id in validation_ids
                    ],
                    dtype=np.float64,
                )
                macro_differences[metric].append(differences)
                values = bootstrap(
                    differences,
                    iterations=args.iterations,
                    seed=args.seed + baseline_index * 100 + mode * 10 + metric_index,
                )
                bootstrap_rows.append(
                    {
                        "baseline": baseline,
                        "mode": mode_name,
                        "metric": metric,
                        "n": len(differences),
                        **values,
                        "iterations": args.iterations,
                    }
                )
        for metric_index, (metric, mode_values) in enumerate(macro_differences.items()):
            # 三种模式是同一批 utterance，先按样本取模式宏平均再 bootstrap。
            differences = np.mean(np.stack(mode_values, axis=0), axis=0)
            values = bootstrap(
                differences,
                iterations=args.iterations,
                seed=args.seed + baseline_index * 100 + 80 + metric_index,
            )
            bootstrap_rows.append(
                {
                    "baseline": baseline,
                    "mode": "macro_m2_m3_m6",
                    "metric": metric,
                    "n": len(differences),
                    **values,
                    "iterations": args.iterations,
                }
            )

    qualitative_rows = []
    for baseline in args.baselines:
        for mode in args.modes:
            mode_name = f"m{mode}"
            ranked = []
            for sample_id in validation_ids:
                delta = (
                    sample_scores[("tgrf", mode_name, sample_id)]["BERTScore"]
                    - sample_scores[(baseline, mode_name, sample_id)]["BERTScore"]
                )
                ranked.append((delta, sample_id))
            for case_type, selected in (
                ("largest_gain", sorted(ranked, reverse=True)[:3]),
                ("largest_drop", sorted(ranked)[:3]),
            ):
                for delta, sample_id in selected:
                    qualitative_rows.append(
                        {
                            "baseline": baseline,
                            "mode": mode_name,
                            "case_type": case_type,
                            "sample_id": sample_id,
                            "sentiment": references[sample_id]["sentiment"],
                            "utterance": references[sample_id]["utterance"],
                            "bertscore_delta": delta,
                            "reference_audio": references[sample_id]["audio"],
                            "reference_visual": references[sample_id]["visual"],
                            "baseline_description": raw_descriptions[(baseline, mode, sample_id)],
                            "tgrf_description": raw_descriptions[("tgrf", mode, sample_id)],
                        }
                    )

    write_tsv(args.output_dir / "field_scores.tsv", field_rows)
    write_tsv(args.output_dir / "sample_scores.tsv", sample_rows)
    write_tsv(args.output_dir / "summary.tsv", summary_rows)
    write_tsv(args.output_dir / "paired_bootstrap.tsv", bootstrap_rows)
    with (args.output_dir / "qualitative_candidates.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in qualitative_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "reference_json": str(args.reference_json),
        "mapping_root": str(args.mapping_root),
        "methods": args.methods,
        "modes": args.modes,
        "samples": len(references),
        "bert_pairs": len(bert_candidates),
        "iterations": args.iterations,
        "summary_sha256": hashlib.sha256(
            (args.output_dir / "summary.tsv").read_bytes()
        ).hexdigest(),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"描述质量评测完成：{args.output_dir}；BERTScore pairs={len(bert_candidates)}")


if __name__ == "__main__":
    main()
