#!/usr/bin/env python3
"""绝对有益性策略实验的前置评分器：仅使用 MOSI train，按视频隔离。"""
import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_mosi_sphf_pilot import DirectHead, build_split, encode, load_json
from run_mosi_cf_residual_pilot import CounterfactualResidualHead, metrics


def partition(ids, seed):
    # 使用末尾片段序号前的视频 ID 分组，禁止同一视频跨分区。
    groups = sorted({sid.rsplit('_', 1)[0] for sid in ids})
    random.Random(seed).shuffle(groups)
    n = len(groups)
    if n < 10:
        raise ValueError('视频数量不足，拒绝进行三分区实验')
    fit = set(groups[:round(n * .5)])
    dev = set(groups[round(n * .5):round(n * .7)])
    policy = set(groups[round(n * .7):])
    assert not (fit & dev or fit & policy or dev & policy)
    return {name: torch.tensor([s.rsplit('_', 1)[0] in g for s in ids])
            for name, g in [('scorer_fit', fit), ('scorer_dev', dev), ('policy_train', policy)]}


def main():
    p = argparse.ArgumentParser()
    for key in ['train-json', 'mapping', 'text-model', 'output-dir']:
        p.add_argument('--' + key, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=False)  # 不覆盖之前的实验结果。
    torch.set_num_threads(4)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    records = load_json(a.train_json)
    mapping = load_json(a.mapping)['mapping']
    ids = [str(r['id']) for r in records]
    assert len(ids) == len(set(ids)), '训练样本 ID 重复'
    assert all(s in mapping for s in ids), 'SFT 描述未覆盖全部 train，不能静默丢样本'
    rows = build_split(records, mapping)
    assert rows[0] == ids
    masks = partition(ids, a.seed)
    manifest = {'seed': a.seed, 'scope': 'MOSI m6 prerequisite pilot, not final benchmark',
                'note': '仅隔离新评分器监督；历史 SFT 生成器可能见过全部 train，不宣称全链路交叉拟合。',
                'inputs': {k: str(getattr(a, k)) for k in ['train_json', 'mapping', 'text_model']},
                'sha256': {k: hashlib.sha256(Path(getattr(a, k)).read_bytes()).hexdigest()
                           for k in ['train_json', 'mapping']},
                'partitions': {k: [s for s, take in zip(ids, mask.tolist()) if take] for k, mask in masks.items()}}
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    for name, mask in masks.items():
        (out / (name + '.json')).write_text(json.dumps([r for r, take in zip(records, mask.tolist()) if take], ensure_ascii=False))
    print(json.dumps({'partition_sizes': {k: int(v.sum()) for k, v in masks.items()} }), flush=True)
    tok = AutoTokenizer.from_pretrained(a.text_model, local_files_only=True)
    enc = AutoModel.from_pretrained(a.text_model, local_files_only=True).to(a.device).eval()
    enc.requires_grad_(False)
    emb = encode(rows[1] + rows[2] + rows[3], tok, enc, a.device, 32)
    del enc
    torch.cuda.empty_cache()
    n = len(ids)
    t, au, vi = [v.to(a.device) for v in emb.split(n)]
    y = rows[4].to(a.device)
    fit, dev = masks['scorer_fit'].to(a.device), masks['scorer_dev'].to(a.device)
    torch.save({'ids': ids, 'text': t.cpu(), 'audio': au.cpu(), 'vision': vi.cpu(), 'labels': y.cpu()}, out / 'embeddings.pt')

    def train(model, residual):
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
        best, state = float('inf'), None
        indices = torch.where(fit)[0]
        for epoch in range(a.epochs):
            model.train()
            for ix in indices[torch.randperm(len(indices), device=a.device)].split(64):
                value = model(t[ix], au[ix], vi[ix])
                pred = value[0] if residual else value
                loss = torch.nn.functional.smooth_l1_loss(pred, y[ix])
                if residual:
                    # 残差幅度正则；空描述严格退化为 Direct 由差分结构保证。
                    loss = loss + .01 * value[2].square().mean()
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            model.eval()
            with torch.no_grad():
                value = model(t[dev], au[dev], vi[dev])
                pred = value[0] if residual else value
                mae = (pred-y[dev]).abs().mean().item()
            if mae < best:
                best, state = mae, copy.deepcopy(model.state_dict())
            if epoch % 10 == 0:
                print(json.dumps({'stage': 'residual' if residual else 'direct', 'epoch': epoch, 'dev_mae': mae}), flush=True)
        model.load_state_dict(state); model.eval()
        return best

    direct = DirectHead(t.shape[1]).to(a.device)
    direct_mae = train(direct, False)
    torch.save(direct.state_dict(), out / 'direct.pth')
    scorer = CounterfactualResidualHead(direct, t.shape[1]).to(a.device)
    residual_mae = train(scorer, True)
    torch.save(scorer.state_dict(), out / 'scorer.pth')
    # 这里只在内部校准集检查评分器；不读取官方 valid/test，也不窥探 policy 分区指标。
    with torch.no_grad():
        dt, da, dv = t[dev], au[dev], vi[dev]
        zero = torch.zeros_like(da)
        base = scorer(dt, zero, zero)[0]
        correct = scorer(dt, da, dv)[0]
        order = torch.roll(torch.arange(len(dt), device=a.device), 1)
        shuffled = scorer(dt, da[order], dv[order])[0]
        assert torch.allclose(base, direct(dt, zero, zero), atol=1e-6)
    result = {'direct_dev_mae': direct_mae, 'scorer_dev_mae': residual_mae,
              'dev_controls': {k: metrics(v.cpu(), y[dev].cpu()) for k, v in [('direct', base), ('correct', correct), ('shuffle', shuffled)]},
              'next_gate': '人工审查评分器是否利用描述；本脚本不自动启动策略训练。'}
    (out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
