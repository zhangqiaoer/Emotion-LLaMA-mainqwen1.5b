#!/usr/bin/env python3
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


VALID_SIZE = 456


DEFAULT_VALID_JSON = Path("/home/zy/mywork/SIMS/valid/valid.json")
DEFAULT_GRPO_MODE3 = Path(
    "/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/"
    "save_checkpoint-sims-qwen1.5b-grpo/mode3/20260615192534/result/results_20260615192534.json"
)
DEFAULT_GRPO_MODE6 = Path(
    "/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/"
    "save_checkpoint-sims-qwen1.5b-grpo/mode6/20260616011902/result/results_20260616011902.json"
)


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def polarity(score):
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


def sign(score):
    if score > 0:
        return 1
    if score < 0:
        return -1
    return 0


def error_hint(pred, gt):
    if pred is None:
        return "parse_failed"
    if sign(pred) < 0 and sign(gt) > 0:
        return "positive_to_negative"
    if sign(pred) > 0 and sign(gt) < 0:
        return "negative_to_positive"
    if abs(pred - gt) >= 1.0:
        return "large_intensity_error"
    return "normal"


def best_slice(path, epoch):
    rows = load_jsonl(path)
    start = epoch * VALID_SIZE
    end = start + VALID_SIZE
    if len(rows) < end:
        raise RuntimeError(f"{path} has {len(rows)} rows, cannot slice epoch {epoch}")
    return rows[start:end]


def stratified_random_indices(valid_rows, total, seed):
    by_pol = defaultdict(list)
    for idx, row in enumerate(valid_rows):
        by_pol[polarity(float(row["label"]["sentiment_score"]))].append(idx)

    # Match the valid-set polarity distribution roughly.
    quotas = {"negative": 32, "positive": 18, "neutral": 10}
    rng = random.Random(seed)
    selected = []
    for pol, quota in quotas.items():
        pool = by_pol[pol][:]
        rng.shuffle(pool)
        selected.extend(pool[:quota])

    if len(selected) < total:
        rest = [i for i in range(len(valid_rows)) if i not in selected]
        rng.shuffle(rest)
        selected.extend(rest[: total - len(selected)])
    return selected[:total]


def hard_error_indices(valid_rows, mode3_rows, mode6_rows, total):
    scored = {}
    for mode, rows in (("mode3", mode3_rows), ("mode6", mode6_rows)):
        for idx, row in enumerate(rows):
            pred = row.get("sent_pred")
            gt = float(row["sent_gt"])
            if pred is None:
                err = 999.0
            else:
                err = abs(float(pred) - gt)
            hint = error_hint(pred, gt)
            current = scored.get(idx)
            if current is None or err > current["error"]:
                scored[idx] = {
                    "idx": idx,
                    "error": err,
                    "mode": mode,
                    "pred": pred,
                    "gt": gt,
                    "hint": hint,
                }

    candidates = [
        item
        for item in scored.values()
        if item["hint"] in {"positive_to_negative", "negative_to_positive", "large_intensity_error", "parse_failed"}
    ]
    candidates.sort(key=lambda x: x["error"], reverse=True)

    selected = []
    seen_videos = set()
    for item in candidates:
        vid = valid_rows[item["idx"]]["video_id"]
        # Keep some diversity; allow repeats only after the first pass.
        if vid in seen_videos:
            continue
        selected.append(item["idx"])
        seen_videos.add(vid)
        if len(selected) >= total:
            break

    if len(selected) < total:
        for item in candidates:
            if item["idx"] not in selected:
                selected.append(item["idx"])
                if len(selected) >= total:
                    break
    return selected[:total], scored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--valid-json", type=Path, default=DEFAULT_VALID_JSON)
    parser.add_argument("--grpo-mode3-results", type=Path, default=DEFAULT_GRPO_MODE3)
    parser.add_argument("--grpo-mode6-results", type=Path, default=DEFAULT_GRPO_MODE6)
    parser.add_argument("--mode3-best-epoch", type=int, default=4)
    parser.add_argument("--mode6-best-epoch", type=int, default=4)
    parser.add_argument("--random-count", type=int, default=60)
    parser.add_argument("--hard-count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/zy/mywork/SIMS/pilot/sims_affective_pilot_input.jsonl"),
    )
    args = parser.parse_args()

    valid_rows = json.load(open(args.valid_json, "r", encoding="utf-8"))
    mode3_rows = best_slice(args.grpo_mode3_results, args.mode3_best_epoch)
    mode6_rows = best_slice(args.grpo_mode6_results, args.mode6_best_epoch)

    random_idxs = stratified_random_indices(valid_rows, args.random_count, args.seed)
    hard_idxs, hard_meta = hard_error_indices(valid_rows, mode3_rows, mode6_rows, args.hard_count)

    ordered = []
    seen = set()
    for source, idxs in (("hard_error", hard_idxs), ("stratified_random", random_idxs)):
        for idx in idxs:
            if idx in seen:
                continue
            seen.add(idx)
            ordered.append((source, idx))

    target_total = args.random_count + args.hard_count
    if len(ordered) < target_total:
        rng = random.Random(args.seed + 1)
        remaining = [i for i in range(len(valid_rows)) if i not in seen]
        rng.shuffle(remaining)
        for idx in remaining[: target_total - len(ordered)]:
            seen.add(idx)
            ordered.append(("fill_random", idx))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for pilot_index, (source, idx) in enumerate(ordered):
            row = valid_rows[idx]
            label = row["label"]
            m3 = mode3_rows[idx]
            m6 = mode6_rows[idx]
            hard = hard_meta.get(idx, {})
            out = {
                "pilot_index": pilot_index,
                "source": source,
                "valid_index": idx,
                "id": row["id"],
                "video_id": row["video_id"],
                "clip_id": row["clip_id"],
                "utterance": row["utterance"],
                "audio_description": row["audio_description"],
                "video_description": row["video_description"],
                "sentiment_score": float(label["sentiment_score"]),
                "annotation": label.get("annotation"),
                "label_T": label.get("label_T"),
                "label_A": label.get("label_A"),
                "label_V": label.get("label_V"),
                "grpo_mode3_pred": m3.get("sent_pred"),
                "grpo_mode6_pred": m6.get("sent_pred"),
                "hard_error_mode": hard.get("mode"),
                "error_type_hint": hard.get("hint", "normal"),
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"Wrote {len(ordered)} samples to {args.output}")


if __name__ == "__main__":
    main()
