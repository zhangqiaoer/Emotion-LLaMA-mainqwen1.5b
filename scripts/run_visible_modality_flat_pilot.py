#!/usr/bin/env python3
"""验证 m2/m3 下可见原始模态与缺失语义想象的增量作用。"""

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_mosi_sphf_pilot import encode, split_perspectives


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-json", required=True)
    parser.add_argument("--valid-json", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--train-visible-dir", required=True)
    parser.add_argument("--valid-visible-dir", required=True)
    parser.add_argument("--mode", type=int, choices=[2, 3], required=True)
    parser.add_argument("--text-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", default="42,111,1111")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    return parser.parse_args()


def label_value(row):
    label = row["label"]
    return float(label["sentiment_score"] if isinstance(label, dict) else label)


def load_split(json_path, mapping, visible_dir, mode):
    records = json.loads(Path(json_path).read_text(encoding="utf-8"))
    ids, texts, descriptions, visible, labels = [], [], [], [], []
    for row in records:
        sample_id = str(row["id"])
        if sample_id not in mapping:
            raise KeyError(f"描述映射缺少样本：{sample_id}")
        audio_text, vision_text = split_perspectives(mapping[sample_id]["description"])
        # m2 缺音频，想象目标为音频描述；m3 缺视觉，目标为视觉描述。
        descriptions.append(audio_text if mode == 2 else vision_text)
        feature = torch.load(Path(visible_dir) / f"{sample_id}.pt", map_location="cpu").float()
        while feature.ndim > 1:
            feature = feature.mean(dim=0)
        ids.append(sample_id); texts.append(row["utterance"]); visible.append(feature); labels.append(label_value(row))
    return ids, texts, descriptions, torch.stack(visible), torch.tensor(labels, dtype=torch.float32)


class DirectVisibleHead(nn.Module):
    """只读取文本与当前真实可见模态，是 m2/m3 的公平 Direct 基线。"""

    def __init__(self, text_dim, visible_dim, hidden=256):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden), nn.GELU())
        self.visible = nn.Sequential(nn.LayerNorm(visible_dim), nn.Linear(visible_dim, hidden), nn.GELU())
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, text, visible, description):
        return self.head(torch.cat([self.text(text), self.visible(visible)], dim=-1)).squeeze(-1)


class FlatVisibleHead(nn.Module):
    """在同一 Direct 输入上加入独立编码的缺失模态想象描述。"""

    def __init__(self, text_dim, visible_dim, hidden=256):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden), nn.GELU())
        self.visible = nn.Sequential(nn.LayerNorm(visible_dim), nn.Linear(visible_dim, hidden), nn.GELU())
        self.description = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden), nn.GELU())
        self.head = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, text, visible, description):
        fused = torch.cat([self.text(text), self.visible(visible), self.description(description)], dim=-1)
        return self.head(fused).squeeze(-1)


def evaluate(prediction, target):
    pred, true = prediction.numpy(), target.numpy()
    nonzero = true != 0
    return {
        "MAE": float(np.mean(np.abs(pred - true))),
        "Corr": float(np.corrcoef(pred, true)[0, 1]),
        "Non0_Acc2": float(accuracy_score(true[nonzero] > 0, pred[nonzero] > 0)),
        "Non0_F1": float(f1_score(true[nonzero] > 0, pred[nonzero] > 0, average="weighted")),
    }


def train_model(model, tensors, args, seed, device):
    text, visible, description, labels = tensors
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(labels), generator=generator)
    dev_count = max(1, round(len(labels) * 0.1)); dev_idx, train_idx = order[:dev_count], order[dev_count:]
    loader = DataLoader(TensorDataset(text[train_idx], visible[train_idx], description[train_idx], labels[train_idx]), batch_size=args.batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_mae, best_state = float("inf"), None
    for _ in range(args.epochs):
        model.train()
        for batch in loader:
            batch = [value.to(device) for value in batch]
            loss = torch.nn.functional.smooth_l1_loss(model(*batch[:3]), batch[3])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(text[dev_idx].to(device), visible[dev_idx].to(device), description[dev_idx].to(device))
            mae = torch.mean(torch.abs(pred - labels[dev_idx].to(device))).item()
        if mae < best_mae:
            best_mae, best_state = mae, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_mae


@torch.no_grad()
def predict(model, tensors, device):
    return model(*(value.to(device) for value in tensors)).float().cpu()


def main():
    args = parse_args(); device = torch.device(args.device)
    mapping = json.loads(Path(args.mapping).read_text(encoding="utf-8"))["mapping"]
    train = load_split(args.train_json, mapping, args.train_visible_dir, args.mode)
    valid = load_split(args.valid_json, mapping, args.valid_visible_dir, args.mode)
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=True)
    encoder = AutoModel.from_pretrained(args.text_model, local_files_only=True).to(device).eval()
    texts = train[1] + train[2] + valid[1] + valid[2]
    embeddings = encode(texts, tokenizer, encoder, device, args.batch_size); del encoder
    sizes = [len(train[1]), len(train[2]), len(valid[1]), len(valid[2])]
    chunks, start = [], 0
    for size in sizes:
        chunks.append(embeddings[start:start + size]); start += size
    train_tensors = (chunks[0], train[3], chunks[1], train[4])
    valid_tensors = (chunks[2], valid[3], chunks[3], valid[4])
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in [int(value) for value in args.seeds.split(",")]:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        for name, cls in (("direct", DirectVisibleHead), ("flat", FlatVisibleHead)):
            model = cls(train_tensors[0].shape[1], train_tensors[1].shape[1]).to(device)
            dev_mae = train_model(model, train_tensors, args, seed, device)
            controls = {"correct": valid_tensors[2], "zero": torch.zeros_like(valid_tensors[2])}
            for shuffle_seed in (42, 111, 1111):
                permutation = torch.randperm(len(valid_tensors[3]), generator=torch.Generator().manual_seed(shuffle_seed))
                controls[f"shuffle_{shuffle_seed}"] = valid_tensors[2][permutation]
            for control, description in controls.items():
                pred = predict(model, (valid_tensors[0], valid_tensors[1], description), device)
                row = {"seed": seed, "model": name, "control": control, "internal_dev_mae": dev_mae}
                row.update(evaluate(pred, valid_tensors[3])); rows.append(row); print(json.dumps(row), flush=True)
            torch.save(model.state_dict(), output / f"{name}_seed{seed}.pth")
    (output / "metrics.json").write_text(json.dumps({"mode": args.mode, "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
