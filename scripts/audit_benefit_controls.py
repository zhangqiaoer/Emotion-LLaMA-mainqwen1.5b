#!/usr/bin/env python3
"""冻结模型的内容干预与按视频配对bootstrap；只读已有checkpoint，不训练。"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_mosi_sphf_pilot import DirectHead, encode, split_perspectives
from run_mosi_cf_residual_pilot import CounterfactualResidualHead, metrics


def cluster_ci(delta, groups):
    # 按视频整体重采样，保留视频内片段相关性；不是独立种子方差。
    unique=sorted(set(groups)); rng=np.random.default_rng(42)
    values=[np.asarray(delta)[np.asarray(groups)==g] for g in unique]
    estimates=[]
    for _ in range(2000):
        blocks=[values[i] for i in rng.integers(0,len(values),len(values))]
        estimates.append(np.concatenate(blocks).mean())
    return {'mean':float(np.mean(delta)), 'ci95':np.quantile(estimates,[.025,.975]).tolist(),
            'video_count':len(unique),'resamples':2000}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True)
    p.add_argument('--tokens',type=int,choices=[160,256],required=True)
    a=p.parse_args(); root=Path(a.root); torch.set_num_threads(2)
    suffix='' if a.tokens==160 else '_tokens256'
    data={name:json.loads((root/f'full_eval_{name}{suffix}'/'evaluation.json').read_text())['rows']
          for name in ['sft','relative','absolute']}
    ids=[r['id'] for r in data['sft']]
    assert all([r['id'] for r in rows]==ids for rows in data.values())
    groups=[s.rsplit('_',1)[0] for s in ids]
    y=torch.tensor([r['label'] for r in data['sft']])
    b=torch.load(root/'scorer_seed42/embeddings.pt',map_location='cpu',weights_only=False)
    index={sid:i for i,sid in enumerate(b['ids'])}
    text=torch.stack([b['text'][index[sid]] for sid in ids])
    direct=DirectHead(text.shape[1]); scorer=CounterfactualResidualHead(direct,text.shape[1])
    scorer.load_state_dict(torch.load(root/'gate_fast_seed42/learned.pth',map_location='cpu',weights_only=True)['state_dict'])
    scorer.eval().requires_grad_(False)
    path='/home/zy/mywork/pretrainedModels/multilingual-e5-base'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    enc=AutoModel.from_pretrained(path,local_files_only=True).eval().requires_grad_(False)
    result={'scope':'259条内部校准集干预；评分器在此选过checkpoint，非独立测试；单种子、10视频，不作确证性显著声明',
            'tokens':a.tokens,'conditions':{}}
    outputs={}; errors={}
    with torch.no_grad():
        z=torch.zeros_like(text); base=scorer(text,z,z)[0]
        for name, rows in data.items():
            parts=[split_perspectives(r['description']) for r in rows]
            emb=encode([s for pair in parts for s in pair],tok,enc,'cpu',32)
            audio,vision=emb[::2],emb[1::2]
            conditions={'correct':scorer(text,audio,vision)[0], 'zero':base,
                        'audio_only':scorer(text,audio,z)[0], 'visual_only':scorer(text,z,vision)[0]}
            original=torch.tensor([r['prediction'] for r in rows])
            if not torch.allclose(conditions['correct'],original,atol=2e-5,rtol=1e-5):
                raise RuntimeError('重算评分不匹配，停止汇总: '+name)
            shuffled=[]
            for seed in range(30):
                rng=np.random.default_rng(seed)
                # 跨视频抽取替代样本，音频与视觉共同替换，保留它们的配对。
                order=[int(rng.choice([i for i,g in enumerate(groups) if g!=group])) for group in groups]
                shuffled.append(scorer(text,audio[order],vision[order])[0])
            sh=torch.stack(shuffled)
            correct_error=(conditions['correct']-y).abs()
            shuffle_error=(sh-y[None]).abs().mean(0)
            errors[name]=correct_error.numpy(); outputs[name]=conditions
            result['conditions'][name]={'metrics':{k:metrics(v,y) for k,v in conditions.items()},
                'shuffle_mae_mean':float((sh-y[None]).abs().mean()),
                'correct_minus_shuffle_mae':cluster_ci((correct_error-shuffle_error).numpy(),groups),
                'correct_minus_direct_mae':cluster_ci((correct_error-(base-y).abs()).numpy(),groups),
                'truncated':sum(r['hit_length_limit_without_eos'] for r in rows),
                'both_fields':sum('[Audio Description]' in r['description'] and '[Visual Description]' in r['description'] for r in rows)}
            print(json.dumps({name:result['conditions'][name]},ensure_ascii=False),flush=True)
    result['policy_minus_sft']={name:cluster_ci(errors[name]-errors['sft'],groups) for name in ['relative','absolute']}
    result['per_video']={name:{g:{'n':groups.count(g),'mae':float(e[np.asarray(groups)==g].mean())} for g in sorted(set(groups))} for name,e in errors.items()}
    out=root/f'controls_tokens{a.tokens}';out.mkdir(exist_ok=False)
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    np.savez(out/'predictions.npz',ids=np.asarray(ids),labels=y.numpy(),**{name+'_'+k:v.numpy() for name,cs in outputs.items() for k,v in cs.items()})
    (out/'DONE').touch()


if __name__=='__main__':main()
