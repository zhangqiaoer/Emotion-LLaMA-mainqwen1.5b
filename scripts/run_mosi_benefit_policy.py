#!/usr/bin/env python3
"""MOSI m6 短程描述策略更新：组内中心化与绝对有益性对照。"""
import os
os.environ.setdefault('UNSLOTH_RETURN_LOGITS', '1')
import argparse
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import numpy as np
import train as training
from minigpt4.common.config import Config
from minigpt4.models.minigpt_v2 import MiniGPTv2
from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset
from minigpt4.tasks.mosi_grpo import MOSIGRPOTask
from run_mosi_sphf_pilot import DirectHead, encode, split_perspectives
from run_mosi_cf_residual_pilot import CounterfactualResidualHead, metrics
from transformers import AutoTokenizer, AutoModel


def advantages(errors, baseline, mode):
    if mode == 'relative':
        return (errors.mean()-errors)/(errors.std(unbiased=False)+1e-4)
    # 不减组内均值：所有描述都不如 Direct 时，绝不奖励其中相对最好的一条。
    utility = baseline-errors
    return (utility.sign() * (utility.abs()-.01).clamp_min(0)/.1).clamp(-2,2)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cfg-path', default='train_configs/qwenmosi_grpo.yaml')
    p.add_argument('--sft', required=True); p.add_argument('--source', required=True)
    p.add_argument('--scorer', required=True); p.add_argument('--output', required=True)
    p.add_argument('--mode', choices=['relative','absolute'], required=True)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--eval-limit',type=int,default=64)
    p.add_argument('--eval-only',action='store_true')
    p.add_argument('--policy-checkpoint',default='')
    p.add_argument('--eval-max-new-tokens',type=int,default=160)
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    source=Path(a.source)
    records=json.loads((source/'policy_train.json').read_text())
    devrecords=json.loads((source/'scorer_dev.json').read_text())[:a.eval_limit]
    texts={str(r['id']):r['utterance'] for r in records+devrecords}
    ds=MOSIImaginationDataset(str(source/'policy_train.json'),6,include_sentiment_in_answer=False)
    dv=MOSIImaginationDataset(str(source/'scorer_dev.json'),6,include_sentiment_in_answer=False)
    cfg=Config(argparse.Namespace(cfg_path=a.cfg_path,options=[]))
    model=MiniGPTv2.from_config(cfg.model_cfg).cuda()
    ck=torch.load(a.sft,map_location='cpu',weights_only=False)['model']
    loaded=model.load_state_dict(ck,strict=False)
    trainable={n for n,v in model.named_parameters() if v.requires_grad}
    missing=trainable-set(ck)
    if missing:
        raise RuntimeError('SFT缺少待训练参数: '+str(sorted(missing)[:20]))
    del ck
    if a.policy_checkpoint:
        if not a.eval_only:
            raise ValueError('策略叠加权重仅用于独立评测，禁止误启动续训')
        overlay=torch.load(a.policy_checkpoint,map_location='cpu',weights_only=False)['model']
        if set(overlay)!=trainable:
            raise ValueError('策略checkpoint参数集合与当前可训练参数不一致')
        model.load_state_dict(overlay,strict=False)
        del overlay
    assert not model.use_gated_sentiment_head
    # 评分器和句编码器放CPU且完全冻结；只在生成器上建立优化器。
    modelpath='/home/zy/mywork/pretrainedModels/multilingual-e5-base'
    tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True)
    enc=AutoModel.from_pretrained(modelpath,local_files_only=True).eval().requires_grad_(False)
    direct=DirectHead(768)
    scorer=CounterfactualResidualHead(direct,768)
    scorer.load_state_dict(torch.load(a.scorer,map_location='cpu',weights_only=True)['state_dict'])
    scorer.eval().requires_grad_(False)
    emb=torch.load(source/'embeddings.pt',map_location='cpu',weights_only=False)
    textemb={sid:v for sid,v in zip(emb['ids'],emb['text'])}
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1e-6,weight_decay=.01)
    helper=MOSIGRPOTask()
    def sample(dataset,i):
        s=torch.utils.data.default_collate([dataset[i]])
        # 描述标签从此处起不进入损失，sentiment只供外部奖励计算。
        s['answer']=['']; s['description_answer']=['']; s['gt_description_answer']=['']
        return {k:v.cuda() if torch.is_tensor(v) else v for k,v in s.items()}
    @torch.no_grad()
    def score(s, descriptions):
        parts=[split_perspectives(x) for x in descriptions]
        e=encode([v for pair in parts for v in pair],tok,enc,'cpu',8)
        t=textemb[str(s['sample_id'][0])].unsqueeze(0).expand(len(parts),-1)
        z=torch.zeros_like(t)
        return scorer(t,e[::2],e[1::2])[0],scorer(t,z,z)[0][0]
    @torch.no_grad()
    def evaluate(tag):
        model.eval(); rows=[]
        for i in range(len(devrecords)):
            s=sample(dv,i)
            # 仅旁路记录原始生成token，不更改generate参数或输出内容。
            raw={}
            original_generate=model.llama_model.generate
            def traced_generate(*args,**kwargs):
                output=original_generate(*args,**kwargs)
                seq=output.sequences if hasattr(output,'sequences') else output
                tokens=seq[0].detach().cpu().tolist()
                eos=kwargs.get('eos_token_id',[])
                eos=[eos] if isinstance(eos,int) else eos
                raw.update({'generated_token_count':len(tokens),'last_token_id':tokens[-1] if tokens else None,
                    'ended_with_eos':bool(tokens and tokens[-1] in eos),
                    'hit_length_limit_without_eos':bool(len(tokens)>=a.eval_max_new_tokens and tokens[-1] not in eos)})
                return output
            model.llama_model.generate=traced_generate
            try:
                generated=model.generate_from_samples(s,max_new_tokens=a.eval_max_new_tokens,num_beams=1,do_sample=False)
            finally:
                model.llama_model.generate=original_generate
            pred,base=score(s,generated)
            rows.append({'id':s['sample_id'][0],'description':generated[0],'prediction':float(pred[0]),'direct':float(base),'label':float(s['sentiment'][0]),**raw})
            if (i+1)%25==0:
                print(json.dumps({'eval_progress':i+1,'total':len(devrecords),'tag':tag}),flush=True)
        y=torch.tensor([r['label'] for r in rows]); yp=torch.tensor([r['prediction'] for r in rows])
        (out/(tag+'.json')).write_text(json.dumps({'scope':'内部校准子集诊断，不是独立测试，不用于选择训练步数','metrics':metrics(yp,y),'rows':rows},ensure_ascii=False,indent=2))
        print(json.dumps({'evaluation':tag,**metrics(yp,y)}),flush=True)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
    if a.eval_only:
        evaluate('evaluation')
        (out/'DONE').touch()
        return
    evaluate('before')
    # 建模和基线评测后重新设置相同随机流，两组使用相同样本顺序。
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    order=torch.randperm(len(ds),generator=torch.Generator().manual_seed(42)).tolist()
    for step in range(a.steps):
        s=sample(ds,order[step%len(order)]); model.eval()
        with torch.no_grad():
            generated=[model.generate_from_samples(s,max_new_tokens=160,num_beams=1,do_sample=True,temperature=1.,top_p=1.)[0] for _ in range(4)]
            pred,base=score(s,generated); label=float(s['sentiment'][0])
            errors=(pred-label).abs(); adv=advantages(errors,abs(float(base)-label),a.mode)
        # 使用有符号、按回答长度平均的策略NLL；本实验不是PPO clipped GRPO。
        # 必须保持训练模式：eval+use_cache可能进入Unsloth原地推理归一化，破坏反向图。
        helper._switch_model_for_training(model)
        model.llama_model.config.use_cache = False
        assert model.training and model.llama_model.training
        opt.zero_grad(); loss_value=0.
        for answer,weight in zip(generated,adv):
            item=dict(s); item['answer']=[answer]
            loss=model(item)['loss']*weight.to('cuda')/4
            if not torch.isfinite(loss): raise RuntimeError('策略损失非有限')
            loss.backward(); loss_value+=float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.)
        if not torch.isfinite(norm): raise RuntimeError('梯度非有限')
        # 首步核验非零梯度参数确实变化，而不只检查 backward 没报错。
        changed_parameter = next((v for v in model.parameters() if v.requires_grad and
                                  v.grad is not None and bool(v.grad.abs().max()>0)), None)
        if changed_parameter is None:
            raise RuntimeError('没有非零生成器梯度，拒绝把冒烟计为通过')
        before_update = changed_parameter.detach().clone() if step == 0 else None
        opt.step()
        if step == 0:
            change = float((changed_parameter.detach()-before_update).abs().max())
            if change == 0:
                raise RuntimeError('优化器未改变生成器参数')
            print(json.dumps({'gradient_check':'passed','parameter_max_change':change}),flush=True)
        assert all(v.grad is None for v in scorer.parameters())
        print(json.dumps({'step':step+1,'loss':loss_value,'grad_norm':float(norm),'utility':(abs(float(base)-label)-errors).tolist(),'advantages':adv.tolist()}),flush=True)
    torch.save({'model':{n:v.cpu() for n,v in model.state_dict().items() if n in trainable},'steps':a.steps,'mode':a.mode},out/'policy_final.pth')
    evaluate('after')
    (out/'DONE').touch()


if __name__=='__main__': main()
