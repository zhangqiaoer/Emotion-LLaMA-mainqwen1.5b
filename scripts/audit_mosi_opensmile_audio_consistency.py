#!/usr/bin/env python3
"""训练描述到 OpenSMILE 的轻量探针，并审计 Correct/Shuffle 声学一致性。"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--text-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-seeds", default="42,111,1111")
    return parser.parse_args()


def load_rows(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    names = payload["feature_names"]
    descriptions = [row["audio_description"] for row in payload["records"]]
    features = torch.tensor(
        [[row["features"][name] for name in names] for row in payload["records"]],
        dtype=torch.float32,
    )
    return names, descriptions, features


@torch.no_grad()
def encode(descriptions, tokenizer, model, device, batch_size):
    rows = []
    for start in range(0, len(descriptions), batch_size):
        # E5 推荐为检索文本增加 passage 前缀；所有描述使用相同前缀，避免引入标签信息。
        batch = ["passage: " + text for text in descriptions[start : start + batch_size]]
        tokens = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
        tokens = {key: value.to(device) for key, value in tokens.items()}
        hidden = model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        rows.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu())
    return torch.cat(rows)


class Probe(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, output_dim))

    def forward(self, inputs):
        return self.net(inputs)


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    names, train_text, train_y = load_rows(args.train)
    valid_names, valid_text, valid_y = load_rows(args.valid)
    assert names == valid_names
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=True)
    encoder = AutoModel.from_pretrained(args.text_model, local_files_only=True).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    train_x = encode(train_text, tokenizer, encoder, device, args.batch_size)
    valid_x = encode(valid_text, tokenizer, encoder, device, args.batch_size)
    del encoder
    mean = train_y.mean(0)
    std = train_y.std(0).clamp_min(1e-6)
    train_y = (train_y - mean) / std
    valid_y = (valid_y - mean) / std
    probe = Probe(train_x.shape[1], train_y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True)
    best_state, best_valid = None, float("inf")
    for epoch in range(args.epochs):
        probe.train()
        for batch_x, batch_y in loader:
            prediction = probe(batch_x.to(device))
            loss = torch.nn.functional.smooth_l1_loss(prediction, batch_y.to(device))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        probe.eval()
        with torch.no_grad():
            valid_loss = torch.nn.functional.mse_loss(probe(valid_x.to(device)), valid_y.to(device)).item()
        if valid_loss < best_valid:
            best_valid = valid_loss
            best_state = {key: value.detach().cpu().clone() for key, value in probe.state_dict().items()}
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(json.dumps({"epoch": epoch, "valid_mse": valid_loss}), flush=True)
    probe.load_state_dict(best_state); probe.eval()
    with torch.no_grad():
        prediction = probe(valid_x.to(device)).cpu()
    correct_error = ((prediction - valid_y) ** 2).mean(dim=1)
    seed_results = []
    for seed in [int(value) for value in args.shuffle_seeds.split(",")]:
        generator = torch.Generator().manual_seed(seed)
        permutation = torch.randperm(len(valid_y), generator=generator)
        shuffled_error = ((prediction - valid_y[permutation]) ** 2).mean(dim=1)
        improvement = shuffled_error - correct_error
        seed_results.append({
            "seed": seed,
            "correct_mse": float(correct_error.mean()),
            "shuffle_mse": float(shuffled_error.mean()),
            "mse_improvement": float(improvement.mean()),
            "paired_accuracy": float((improvement > 0).float().mean()),
            "standard_error": float(improvement.std(unbiased=True) / np.sqrt(len(improvement))),
        })
    result = {
        "train_samples": len(train_x), "valid_samples": len(valid_x), "feature_names": names,
        "best_valid_mse": best_valid, "seed_results": seed_results,
        "mean_mse_improvement": float(np.mean([row["mse_improvement"] for row in seed_results])),
        "mean_paired_accuracy": float(np.mean([row["paired_accuracy"] for row in seed_results])),
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "feature_mean": mean, "feature_std": std, "feature_names": names}, output.parent / "probe_best.pth")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
