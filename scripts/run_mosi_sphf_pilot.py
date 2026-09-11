#!/usr/bin/env python3
"""MOSI m6 语义视角分层融合（SPHF）的独立可行性验证。"""

import argparse
import copy
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-json", required=True)
    parser.add_argument("--valid-json", required=True)
    parser.add_argument("--tgrf-map", required=True)
    parser.add_argument("--oracle-map", default="")
    parser.add_argument("--text-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    return parser.parse_args()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_perspectives(description):
    """按结构化字段拆分音频与视觉视角，缺失字段用显式空描述代替。"""
    text = str(description)
    audio = re.search(r"\[Audio Description\]\s*:\s*(.*?)(?=\n\s*\[|$)", text, re.I | re.S)
    vision = re.search(r"\[Visual Description\]\s*:\s*(.*?)(?=\n\s*\[|$)", text, re.I | re.S)
    return (
        audio.group(1).strip() if audio else "no audio perspective",
        vision.group(1).strip() if vision else "no visual perspective",
    )


@torch.no_grad()
def encode(texts, tokenizer, encoder, device, batch_size):
    rows = []
    for start in range(0, len(texts), batch_size):
        batch = ["passage: " + str(text) for text in texts[start : start + batch_size]]
        tokens = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
        tokens = {key: value.to(device) for key, value in tokens.items()}
        hidden = encoder(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        rows.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu())
    return torch.cat(rows)


def build_split(records, mapping):
    ids, text, audio, vision, labels = [], [], [], [], []
    for row in records:
        sample_id = str(row["id"])
        if sample_id not in mapping:
            continue
        audio_text, vision_text = split_perspectives(mapping[sample_id]["description"])
        ids.append(sample_id)
        text.append(row["utterance"])
        audio.append(audio_text)
        vision.append(vision_text)
        # MOSI 预处理文件把连续情感分数与离散情绪编码共同保存在 label 字典中；
        # 本实验只使用 sentiment_score，避免误把 emo_code 当成回归目标。
        label = row["label"]
        labels.append(float(label["sentiment_score"] if isinstance(label, dict) else label))
    return ids, text, audio, vision, torch.tensor(labels, dtype=torch.float32)


class DirectHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, 1))

    def forward(self, text, audio, vision):
        return self.net(text).squeeze(-1)


class FlatHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(input_dim * 3), nn.Linear(input_dim * 3, hidden_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, 1))

    def forward(self, text, audio, vision):
        return self.net(torch.cat([text, audio, vision], dim=-1)).squeeze(-1)


class SPHFHead(nn.Module):
    """先交互两个缺失模态视角，再由可见文本逐层查询语义证据。"""

    def __init__(self, input_dim, hidden_dim=256, heads=4):
        super().__init__()
        self.text_proj = nn.Linear(input_dim, hidden_dim)
        self.audio_proj = nn.Linear(input_dim, hidden_dim)
        self.vision_proj = nn.Linear(input_dim, hidden_dim)
        self.status = nn.Parameter(torch.zeros(1, 2, hidden_dim))
        self.perspective_attn = nn.MultiheadAttention(hidden_dim, heads, dropout=0.1, batch_first=True)
        self.cross_attn_1 = nn.MultiheadAttention(hidden_dim, heads, dropout=0.1, batch_first=True)
        self.cross_attn_2 = nn.MultiheadAttention(hidden_dim, heads, dropout=0.1, batch_first=True)
        self.norm_p = nn.LayerNorm(hidden_dim)
        self.norm_1 = nn.LayerNorm(hidden_dim)
        self.norm_2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim * 2, hidden_dim))
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, text, audio, vision):
        query = self.text_proj(text).unsqueeze(1)
        perspectives = torch.stack([self.audio_proj(audio), self.vision_proj(vision)], dim=1) + self.status
        mixed, _ = self.perspective_attn(perspectives, perspectives, perspectives, need_weights=False)
        perspectives = self.norm_p(perspectives + mixed)
        update, _ = self.cross_attn_1(query, perspectives, perspectives, need_weights=False)
        query = self.norm_1(query + update)
        update, _ = self.cross_attn_2(query, perspectives, perspectives, need_weights=False)
        query = self.norm_2(query + update)
        query = query + self.ffn(query)
        return self.head(query[:, 0]).squeeze(-1)


def metrics(prediction, label):
    pred, true = prediction.numpy(), label.numpy()
    nonzero = true != 0
    return {
        "MAE": float(np.mean(np.abs(pred - true))),
        "Corr": float(np.corrcoef(pred, true)[0, 1]),
        "Non0_Acc2": float(accuracy_score(true[nonzero] > 0, pred[nonzero] > 0)),
        "Non0_F1": float(f1_score(true[nonzero] > 0, pred[nonzero] > 0, average="weighted")),
    }


def train_model(model, tensors, seed, args, device):
    text, audio, vision, label = tensors
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(label), generator=generator)
    dev_size = max(1, int(round(len(label) * 0.1)))
    dev_index, train_index = order[:dev_size], order[dev_size:]
    loader = DataLoader(TensorDataset(text[train_index], audio[train_index], vision[train_index], label[train_index]), batch_size=args.batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_state, best_dev = None, float("inf")
    for epoch in range(args.epochs):
        model.train()
        for batch in loader:
            batch = [value.to(device) for value in batch]
            loss = torch.nn.functional.smooth_l1_loss(model(*batch[:3]), batch[3])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            dev_pred = model(text[dev_index].to(device), audio[dev_index].to(device), vision[dev_index].to(device))
            dev_mae = torch.mean(torch.abs(dev_pred - label[dev_index].to(device))).item()
        if dev_mae < best_dev:
            best_dev = dev_mae
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_dev


@torch.no_grad()
def predict(model, text, audio, vision, device):
    model.eval()
    return model(text.to(device), audio.to(device), vision.to(device)).float().cpu()


def main():
    args = parse_args()
    device = torch.device(args.device)
    train_records, valid_records = load_json(args.train_json), load_json(args.valid_json)
    tgrf_map = load_json(args.tgrf_map)["mapping"]
    oracle_map = load_json(args.oracle_map)["mapping"] if args.oracle_map else None
    train = build_split(train_records, tgrf_map)
    valid = build_split(valid_records, tgrf_map)
    oracle_valid = build_split(valid_records, oracle_map) if oracle_map else None
    if train[0] != [str(row["id"]) for row in train_records]:
        raise ValueError("描述映射与数据样本未完整对齐")
    if oracle_valid is not None and valid[0] != oracle_valid[0]:
        raise ValueError("Oracle 描述映射与验证样本未完整对齐")
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=True)
    encoder = AutoModel.from_pretrained(args.text_model, local_files_only=True).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    all_texts = train[1] + train[2] + train[3] + valid[1] + valid[2] + valid[3]
    if oracle_valid is not None:
        all_texts += oracle_valid[2] + oracle_valid[3]
    embeddings = encode(all_texts, tokenizer, encoder, device, args.batch_size)
    del encoder
    sizes = [len(train[1]), len(train[2]), len(train[3]), len(valid[1]), len(valid[2]), len(valid[3])]
    if oracle_valid is not None:
        sizes += [len(oracle_valid[2]), len(oracle_valid[3])]
    chunks, start = [], 0
    for size in sizes:
        chunks.append(embeddings[start : start + size]); start += size
    tr = (chunks[0], chunks[1], chunks[2], train[4])
    va = (chunks[3], chunks[4], chunks[5], valid[4])
    oracle_audio = oracle_vision = None
    if oracle_valid is not None:
        oracle_audio, oracle_vision = chunks[6], chunks[7]
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in [int(value) for value in args.seeds.split(",")]:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        for name, cls in (("direct", DirectHead), ("flat", FlatHead), ("sphf", SPHFHead)):
            model = cls(tr[0].shape[1]).to(device)
            best_dev = train_model(model, tr, seed, args, device)
            controls = {"correct": (va[1], va[2]), "zero": (torch.zeros_like(va[1]), torch.zeros_like(va[2]))}
            if oracle_valid is not None:
                controls["oracle"] = (oracle_audio, oracle_vision)
            for shuffle_seed in (42, 111, 1111):
                permutation = torch.randperm(len(va[3]), generator=torch.Generator().manual_seed(shuffle_seed))
                controls[f"shuffle_{shuffle_seed}"] = (va[1][permutation], va[2][permutation])
            for control, (audio, vision) in controls.items():
                row = {"seed": seed, "model": name, "control": control, "internal_dev_mae": best_dev}
                row.update(metrics(predict(model, va[0], audio, vision, device), va[3]))
                results.append(row); print(json.dumps(row), flush=True)
            torch.save(model.state_dict(), output_dir / f"{name}_seed{seed}.pth")
    payload = {"protocol": "train 内部 90/10 选模，官方 valid 仅最终评测", "results": results}
    (output_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
