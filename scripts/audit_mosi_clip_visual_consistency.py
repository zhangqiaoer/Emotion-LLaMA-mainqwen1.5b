#!/usr/bin/env python3
"""用与视觉特征同源的 CLIP 投影审计视觉描述 Correct/Shuffle 一致性。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    parser.add_argument("--vision-dir", required=True)
    parser.add_argument("--clip-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", default="42,111,1111")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    records = json.loads(Path(args.json).read_text(encoding="utf-8"))
    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(
        args.clip_model, local_files_only=True
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        args.clip_model, local_files_only=True
    )

    vision_rows = []
    for record in records:
        feature = torch.load(
            Path(args.vision_dir) / f"{record['id']}.pt",
            map_location="cpu",
        ).float().mean(dim=0)
        vision_rows.append(feature)
    vision = torch.stack(vision_rows).to(device)
    # 预提取文件保存的是 CLIPVisionModel.pooler_output，因此补上原模型的
    # visual_projection 后，才与 CLIP text projection 位于同一 768 维空间。
    vision = F.normalize(model.visual_projection(vision), dim=-1).cpu()

    descriptions = [
        "a video frame of a person whose face " + r["video_description"]
        for r in records
    ]
    text_rows = []
    for start in range(0, len(descriptions), args.batch_size):
        tokens = tokenizer(
            descriptions[start : start + args.batch_size],
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        # Transformers 新版本的 get_text_features 可能返回模型输出结构体，
        # 因此显式复现 CLIP 文本路径：pooler_output 再经过 text_projection。
        text_outputs = model.text_model(**tokens, return_dict=True)
        text_features = model.text_projection(text_outputs.pooler_output)
        text_rows.append(
            F.normalize(text_features.float(), dim=-1).cpu()
        )
    text = torch.cat(text_rows)
    correct = (vision * text).sum(dim=-1)

    seed_results = []
    for seed in [int(x) for x in args.seeds.split(",")]:
        generator = torch.Generator().manual_seed(seed)
        permutation = torch.randperm(len(text), generator=generator)
        fixed = permutation == torch.arange(len(text))
        if fixed.any():
            permutation[fixed] = torch.roll(permutation, 1)[fixed]
        shuffled = (vision * text[permutation]).sum(dim=-1)
        margin = correct - shuffled
        seed_results.append(
            {
                "seed": seed,
                "correct_cosine": float(correct.mean()),
                "shuffle_cosine": float(shuffled.mean()),
                "cosine_margin": float(margin.mean()),
                "paired_accuracy": float((margin > 0).float().mean()),
                "margin_std": float(margin.std(unbiased=False)),
                "standard_error": float(
                    margin.std(unbiased=True) / np.sqrt(len(margin))
                ),
            }
        )
    result = {
        "samples": len(records),
        "clip_model": args.clip_model,
        "seed_results": seed_results,
        "mean_margin": float(
            np.mean([row["cosine_margin"] for row in seed_results])
        ),
        "mean_paired_accuracy": float(
            np.mean([row["paired_accuracy"] for row in seed_results])
        ),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
