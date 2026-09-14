#!/usr/bin/env python3
"""复用已隔离的评分器缓存，快速比较学习门控与固定门控；不更新生成器。"""
import argparse
import copy
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_mosi_sphf_pilot import DirectHead
from run_mosi_cf_residual_pilot import CounterfactualResidualHead, metrics


class FixedGateHead(CounterfactualResidualHead):
    def forward(self, text, audio, vision):
        self.direct_head.eval()
        with torch.no_grad():
            direct = self.direct_head(text, audio, vision)
        zero = torch.zeros_like(audio)
        delta = (self.residual(self._features(text, audio, vision)) -
                 self.residual(self._features(text, zero, zero))).squeeze(-1)
        correction = self.fixed_gate * delta
        return direct + correction, direct, correction


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=80)
    a = p.parse_args()
    torch.set_num_threads(2)
    root, out = Path(a.source), Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((root/'manifest.json').read_text())
    b = torch.load(root/'embeddings.pt', map_location='cpu', weights_only=False)
    masks = {key: torch.tensor([s in set(ids) for s in b['ids']])
             for key, ids in manifest['partitions'].items()}
    fit, dev = masks['scorer_fit'], masks['scorer_dev']
    assert not (fit & dev).any()
    t, au, vi, y = [b[k] for k in ['text', 'audio', 'vision', 'labels']]
    results = {}
    for name, gate in [('learned', None), ('fixed05', .5), ('fixed10', 1.)]:
        # 各条件重置相同初始化、打乱顺序与 dropout 随机流，不重新拟合 Direct。
        torch.manual_seed(42)
        direct = DirectHead(t.shape[1])
        direct.load_state_dict(torch.load(root/'direct.pth', map_location='cpu', weights_only=True))
        cls = CounterfactualResidualHead if gate is None else FixedGateHead
        model = cls(direct, t.shape[1])
        if gate is not None:
            model.fixed_gate = gate
            model.gate.requires_grad_(False)
        opt = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=5e-4, weight_decay=1e-4)
        best, state = float('inf'), None
        indices = torch.where(fit)[0]
        for epoch in range(a.epochs):
            model.train()
            for ix in indices[torch.randperm(len(indices))].split(64):
                pred, _, residual = model(t[ix], au[ix], vi[ix])
                loss = torch.nn.functional.smooth_l1_loss(pred, y[ix]) + .01*residual.square().mean()
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                err = (model(t[dev], au[dev], vi[dev])[0]-y[dev]).abs().mean().item()
            if err < best:
                best, state = err, copy.deepcopy(model.state_dict())
            if epoch % 20 == 0:
                print(json.dumps({'condition': name, 'epoch': epoch, 'dev_mae': err}), flush=True)
        model.load_state_dict(state); model.eval()
        torch.save({'state_dict': state, 'fixed_gate': gate}, out/(name+'.pth'))
        with torch.no_grad():
            dt, da, dv, dy = t[dev], au[dev], vi[dev], y[dev]
            zero = torch.zeros_like(da)
            base = model(dt, zero, zero)[0]
            pred = model(dt, da, dv)[0]
            assert torch.allclose(base, direct(dt, zero, zero), atol=1e-6)
            utility = (base-dy).abs()-(pred-dy).abs()
            # 固定三十个跨视频置换对照，不以打乱结果选择 checkpoint。
            groups = [s.rsplit('_', 1)[0] for s, take in zip(b['ids'], dev.tolist()) if take]
            shuffle = []
            for seed in range(30):
                rng = torch.Generator().manual_seed(seed)
                order = []
                for group in groups:
                    pool = [i for i, g in enumerate(groups) if g != group]
                    order.append(pool[int(torch.randint(len(pool), (1,), generator=rng))])
                sp = model(dt, da[order], dv[order])[0]
                shuffle.append(float((sp-dy).abs().mean()))
            results[name] = {'direct': metrics(base,dy), 'correct': metrics(pred,dy),
                'mean_abs_correction': float((pred-base).abs().mean()),
                'benefit_gt_001': int((utility>.01).sum()), 'harm_gt_001': int((utility<-.01).sum()),
                'shuffle_mae_mean': float(torch.tensor(shuffle).mean()),
                'shuffle_mae_std': float(torch.tensor(shuffle).std())}
        print(json.dumps({name:results[name]}), flush=True)
        (out/'summary.json').write_text(json.dumps({'source': str(root), 'epochs': a.epochs,
            'scope': '内部校准集快速诊断，不是测试集结论；未更新生成器', 'conditions':results},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
