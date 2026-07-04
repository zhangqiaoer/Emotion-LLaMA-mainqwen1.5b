#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/home/zy/mywork/SIMS/pilot/sims_affective_pilot_qwen3max.jsonl"),
    )
    args = parser.parse_args()

    rows = list(iter_jsonl(args.input))
    print("rows:", len(rows))
    print("ambiguity:", Counter(r.get("ambiguity") for r in rows))
    print("annotation:", Counter(r.get("annotation") for r in rows))
    print("error hints:", Counter(r.get("error_type_hint") for r in rows))
    missing = []
    for r in rows:
        for k in [
            "audio_affective_description",
            "video_affective_description",
            "sentiment_evidence",
            "ambiguity",
        ]:
            if not r.get(k):
                missing.append((r.get("id"), k))
    print("missing fields:", len(missing))
    for item in missing[:20]:
        print("missing", item)

    print("\nexamples:")
    for r in rows[:5]:
        print("-" * 80)
        print("id:", r["id"], "score:", r["sentiment_score"], "ann:", r["annotation"])
        print("utt:", r["utterance"])
        print("audio_aff:", r.get("audio_affective_description"))
        print("video_aff:", r.get("video_affective_description"))
        print("evidence:", r.get("sentiment_evidence"))
        print("ambiguity:", r.get("ambiguity"))


if __name__ == "__main__":
    main()
