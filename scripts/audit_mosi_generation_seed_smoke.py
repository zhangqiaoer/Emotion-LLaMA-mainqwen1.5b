#!/usr/bin/env python3
"""审计 MOSI 生成阶段冒烟是否真正受随机种子控制。"""

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path


def locate_result(root: Path, seed: int, method: str, mode: int) -> Path:
    result_root = root / f"seed{seed}" / method / f"mode{mode}" / "20*" / "result"
    # 正式多 epoch 训练会冻结 best_epoch_results；1-epoch 冒烟只保留
    # sample_results_valid_epoch0。两者内容结构相同，均可用于生成哈希审计。
    patterns = [
        result_root / "best_epoch_results.jsonl",
        result_root / "sample_results_valid_epoch*.jsonl",
    ]
    candidates = [
        Path(path)
        for pattern in patterns
        for path in glob.glob(str(pattern))
    ]
    if not candidates:
        raise FileNotFoundError(f"没有找到 validation 逐样本结果：{result_root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def read_signature(path: Path):
    labels = []
    generations = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            labels.append(row.get("sent_gt"))
            generations.append(str(row.get("generated", "")).strip())
    payload = json.dumps(generations, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return labels, generations, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[111, 1111])
    parser.add_argument("--methods", nargs="+", default=["sft", "standard_grpo", "tgrf"])
    parser.add_argument("--mode", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = []
    for method in args.methods:
        method_rows = []
        reference_labels = None
        for seed in args.seeds:
            path = locate_result(args.root, seed, method, args.mode)
            labels, generations, digest = read_signature(path)
            if reference_labels is None:
                reference_labels = labels
            elif labels != reference_labels:
                raise RuntimeError(f"{method} 不同 seed 的样本顺序或标签不一致")
            method_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "mode": args.mode,
                    "samples": len(generations),
                    "generation_sha256": digest,
                    "path": str(path),
                }
            )
        # 只比较生成文本的规范化哈希；若完全相同，说明随机种子没有真正进入生成训练。
        if len({row["generation_sha256"] for row in method_rows}) != len(method_rows):
            raise RuntimeError(f"{method} 的不同 seed 生成哈希重复，禁止启动正式多种子")
        rows.extend(method_rows)

    payload = {"status": "PASS", "rows": rows}
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
