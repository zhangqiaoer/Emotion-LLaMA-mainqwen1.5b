#!/usr/bin/env python3
"""MOSI m6：冻结 Direct 后训练带 Correct/Shuffle 约束的语义残差。"""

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
from run_mosi_sphf_pilot import DirectHead, build_split, encode, load_json


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-json", required=True)
    parser.add_argument("--valid-json", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--text-model", required=True)
    parser.add_argument("--direct-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lambda-cf", type=float, default=0.2)
    parser.add_argument("--cf-margin", type=float, default=0.02)
    parser.add_argument("--lambda-residual", type=float, default=0.01)
    return parser.parse_args()


class CounterfactualResidualHead(nn.Module):
    """描述仅能修改冻结 Direct；零描述通过差分结构严格退化为 Direct。"""

    def __init__(self, direct_head, input_dim, hidden=256):
        super().__init__()
        self.direct_head = direct_head
        for parameter in self.direct_head.parameters():
            parameter.requires_grad_(False)
        self.text = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden), nn.GELU())
        self.audio = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden), nn.GELU())
        self.vision = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden), nn.GELU())
        self.residual = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1))
        self.gate = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1))
        # 从保守策略开始：初始残差为零、gate 较小，避免随机描述破坏 Direct。
        nn.init.zeros_(self.residual[-1].weight); nn.init.zeros_(self.residual[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.constant_(self.gate[-1].bias, -2.0)

    def _features(self, text, audio, vision):
        return torch.cat([self.text(text), self.audio(audio), self.vision(vision)], dim=-1)

    def forward(self, text, audio, vision):
        self.direct_head.eval()
        with torch.no_grad():
            direct = self.direct_head(text, audio, vision)
        features = self._features(text, audio, vision)
        zero = torch.zeros_like(audio)
        zero_features = self._features(text, zero, zero)
        # 同一网络做内容差分，所有只依赖文本或全局偏置的修正都会抵消。
        delta = self.residual(features).squeeze(-1) - self.residual(zero_features).squeeze(-1)
        gate = torch.sigmoid(self.gate(features).squeeze(-1))
        return direct + gate * delta, direct, gate * delta


def metrics(prediction, label):
    pred, true = prediction.numpy(), label.numpy(); nonzero = true != 0
    return {
        "MAE": float(np.mean(np.abs(pred - true))),
        "Corr": float(np.corrcoef(pred, true)[0, 1]),
        "Non0_Acc2": float(accuracy_score(true[nonzero] > 0, pred[nonzero] > 0)),
        "Non0_F1": float(f1_score(true[nonzero] > 0, pred[nonzero] > 0, average="weighted")),
    }


@torch.no_grad()
def run_control(model, text, audio, vision, labels, device):
    model.eval(); prediction, direct, residual = model(text.to(device), audio.to(device), vision.to(device))
    row = metrics(prediction.cpu(), labels)
    row.update({"mean_abs_residual": float(residual.abs().mean()), "mean_gate_effect": float((prediction-direct).abs().mean())})
    return row, prediction.cpu()


def main():
    args = parse_args(); device = torch.device(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    mapping = load_json(args.mapping)["mapping"]
    train_records, valid_records = load_json(args.train_json), load_json(args.valid_json)
    train = build_split(train_records, mapping); valid = build_split(valid_records, mapping)
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=True)
    encoder = AutoModel.from_pretrained(args.text_model, local_files_only=True).to(device).eval()
    all_text = train[1] + train[2] + train[3] + valid[1] + valid[2] + valid[3]
    embeddings = encode(all_text, tokenizer, encoder, device, args.batch_size); del encoder
    sizes = [len(train[1]), len(train[2]), len(train[3]), len(valid[1]), len(valid[2]), len(valid[3])]
    chunks, start = [], 0
    for size in sizes: chunks.append(embeddings[start:start+size]); start += size
    tr = (chunks[0], chunks[1], chunks[2], train[4]); va = (chunks[3], chunks[4], chunks[5], valid[4])
    direct = DirectHead(tr[0].shape[1]); direct.load_state_dict(torch.load(args.direct_checkpoint, map_location="cpu"))
    model = CounterfactualResidualHead(direct, tr[0].shape[1]).to(device)
    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(tr[3]), generator=generator); dev_n = max(1, round(len(tr[3])*0.1))
    dev_idx, train_idx = order[:dev_n], order[dev_n:]
    loader = DataLoader(TensorDataset(*(x[train_idx] for x in tr)), batch_size=args.batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    best_mae, best_state = float("inf"), None
    for epoch in range(args.epochs):
        model.train(); epoch_rows=[]
        for text, audio, vision, label in loader:
            text,audio,vision,label = (x.to(device) for x in (text,audio,vision,label))
            correct, _, residual = model(text,audio,vision)
            permutation = torch.roll(torch.arange(len(label), device=device), 1)
            shuffled, _, _ = model(text,audio[permutation],vision[permutation])
            correct_error = torch.abs(correct-label); shuffle_error = torch.abs(shuffled-label)
            sentiment_loss = torch.nn.functional.smooth_l1_loss(correct,label)
            cf_loss = torch.relu(args.cf_margin + correct_error - shuffle_error).mean()
            residual_loss = residual.square().mean()
            loss = sentiment_loss + args.lambda_cf*cf_loss + args.lambda_residual*residual_loss
            optimizer.zero_grad(); loss.backward(); optimizer.step(); epoch_rows.append((loss.item(),cf_loss.item()))
        model.eval()
        with torch.no_grad():
            dev_pred,_,_=model(tr[0][dev_idx].to(device),tr[1][dev_idx].to(device),tr[2][dev_idx].to(device))
            dev_mae=torch.mean(torch.abs(dev_pred-tr[3][dev_idx].to(device))).item()
        if dev_mae < best_mae: best_mae,best_state=dev_mae,copy.deepcopy(model.state_dict())
        if epoch%10==0 or epoch==args.epochs-1:
            print(json.dumps({"epoch":epoch,"dev_mae":dev_mae,"loss":float(np.mean([x[0] for x in epoch_rows])),"cf_loss":float(np.mean([x[1] for x in epoch_rows]))}),flush=True)
    model.load_state_dict(best_state)
    controls={"correct":(va[1],va[2]),"zero":(torch.zeros_like(va[1]),torch.zeros_like(va[2]))}
    for seed in (42,111,1111):
        perm=torch.randperm(len(va[3]),generator=torch.Generator().manual_seed(seed)); controls[f"shuffle_{seed}"]=(va[1][perm],va[2][perm])
    results=[]; predictions={"label":va[3].numpy()}
    for name,(audio,vision) in controls.items():
        row,pred=run_control(model,va[0],audio,vision,va[3],device); row["control"]=name; results.append(row); predictions[name]=pred.numpy(); print(json.dumps(row),flush=True)
    output=Path(args.output_dir); output.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),output/"cf_residual_best.pth"); np.savez(output/"predictions.npz",**predictions)
    (output/"metrics.json").write_text(json.dumps({"seed":args.seed,"internal_dev_mae":best_mae,"lambda_cf":args.lambda_cf,"cf_margin":args.cf_margin,"results":results},ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__": main()
