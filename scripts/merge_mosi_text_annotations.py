#!/usr/bin/env python3
"""按 sample_id 无损合并 MOSI 文本语义标注，目标目录已有结果优先。"""

import argparse
import json
from pathlib import Path


def read_jsonl(path):
    rows = {}
    if not path.exists():
        return rows
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if set(row) != {"sample_id", "text_description"}:
            raise ValueError(f"{path}:{line_no} 字段不符合标注协议")
        sample_id = str(row["sample_id"])
        if sample_id in rows:
            raise ValueError(f"{path}:{line_no} 重复 sample_id={sample_id}")
        rows[sample_id] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/home/zy/mywork/cmumosi-process")
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--source-dir", action="append", default=[])
    args = parser.parse_args()
    target = Path(args.target_dir)
    target.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        raw = json.loads(
            (Path(args.data_root) / split / f"{split}.json").read_text(encoding="utf-8")
        )
        order = [str(row["id"]) for row in raw]
        allowed = set(order)
        # 目标目录优先：新返回的合法结果不会被旧模型覆盖。
        merged = read_jsonl(target / f"{split}.jsonl")
        for source_dir in args.source_dir:
            for sample_id, row in read_jsonl(Path(source_dir) / f"{split}.jsonl").items():
                merged.setdefault(sample_id, row)
        unexpected = set(merged) - allowed
        if unexpected:
            raise ValueError(f"{split} 存在数据集外 ID: {sorted(unexpected)[:5]}")
        rows = [merged[sample_id] for sample_id in order if sample_id in merged]
        jsonl_tmp = target / f"{split}.jsonl.tmp"
        json_tmp = target / f"{split}.json.tmp"
        jsonl_tmp.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        json_tmp.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        jsonl_tmp.replace(target / f"{split}.jsonl")
        json_tmp.replace(target / f"{split}.json")
        print(f"{split}: {len(rows)}/{len(order)}")


if __name__ == "__main__":
    main()
