#!/usr/bin/env python3
"""从 normal 结果构造确定性的跨视频想象描述负例。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def video_id(sample_id):
    """MOSI sample_id 最后一个下划线后的数字是片段编号。"""
    return str(sample_id).rsplit("_", 1)[0]


def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    required = {"sample_id", "generated", "sent_gt"}
    if not rows or any(not required.issubset(row) for row in rows):
        raise ValueError(f"输入缺少必要字段 {sorted(required)}: {path}")
    return rows


def build_cross_video(rows, rng):
    """用二分图最优匹配生成一一对应、且来源视频不同的全局置换。"""
    n = len(rows)
    target_video = np.array([video_id(row["sample_id"]) for row in rows])
    source_video = target_video.copy()
    cost = rng.random((n, n))
    cost[target_video[:, None] == source_video[None, :]] = 1e6
    target_indices, source_indices = linear_sum_assignment(cost)
    if np.any(target_video[target_indices] == source_video[source_indices]):
        raise RuntimeError("无法构造完整的跨视频一一置换")
    return dict(zip(target_indices.tolist(), source_indices.tolist()))


def build_opposite_polarity(rows, rng):
    """构造跨视频且极性相反的压力测试；允许复用来源样本。"""
    mapping = {}
    for target_index, target in enumerate(rows):
        target_sign = np.sign(float(target["sent_gt"]))
        candidates = []
        for source_index, source in enumerate(rows):
            source_sign = np.sign(float(source["sent_gt"]))
            different_video = video_id(target["sample_id"]) != video_id(
                source["sample_id"]
            )
            opposite = source_sign == -target_sign if target_sign != 0 else source_sign != 0
            if different_video and opposite:
                candidates.append(source_index)
        if not candidates:
            raise RuntimeError(f"样本 {target['sample_id']} 没有可用的相反极性来源")
        mapping[target_index] = int(rng.choice(candidates))
    return mapping


def serialize(rows, index_mapping, control, seed, output_path):
    mapping = {}
    same_video = 0
    polarity_agreement = 0
    target_labels = []
    source_labels = []
    for target_index, source_index in index_mapping.items():
        target = rows[target_index]
        source = rows[source_index]
        target_id = str(target["sample_id"])
        mapping[target_id] = {
            "source_id": str(source["sample_id"]),
            "description": source["generated"],
            "target_sentiment": float(target["sent_gt"]),
            "source_sentiment": float(source["sent_gt"]),
        }
        same_video += video_id(target_id) == video_id(source["sample_id"])
        polarity_agreement += np.sign(float(target["sent_gt"])) == np.sign(
            float(source["sent_gt"])
        )
        target_labels.append(float(target["sent_gt"]))
        source_labels.append(float(source["sent_gt"]))
    payload = {
        "metadata": {
            "control": control,
            "seed": seed,
            "count": len(mapping),
            "same_video_rate": same_video / len(mapping),
            "same_polarity_rate": polarity_agreement / len(mapping),
            "label_corr": float(np.corrcoef(target_labels, source_labels)[0, 1]),
            "mean_abs_label_gap": float(
                np.mean(np.abs(np.array(target_labels) - np.array(source_labels)))
            ),
        },
        "mapping": mapping,
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload["metadata"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="normal sample_results JSONL")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_rows(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    controls = {
        "global_shuffle": build_cross_video(rows, rng),
        "opposite_shuffle": build_opposite_polarity(rows, rng),
    }
    for control, mapping in controls.items():
        output_path = output_dir / f"{control}_seed{args.seed}.json"
        metadata = serialize(rows, mapping, control, args.seed, output_path)
        print(json.dumps({"path": str(output_path), **metadata}, ensure_ascii=False))


if __name__ == "__main__":
    main()
