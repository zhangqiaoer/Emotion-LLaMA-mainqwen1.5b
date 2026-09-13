#!/usr/bin/env python3
"""MOSI m6：学习无标签候选效用 critic，并在 validation 上选择 K=4 想象。"""

import argparse, copy, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_mosi_cf_residual_pilot import CounterfactualResidualHead, metrics
from run_mosi_sphf_pilot import DirectHead, build_split, encode, load_json

def args():
    p=argparse.ArgumentParser()
    for name in ("train-json","valid-json","train-map-root","valid-map-root","text-model","direct-checkpoint","residual-checkpoint","output-dir"): p.add_argument("--"+name,required=True)
    p.add_argument("--device",default="cpu"); p.add_argument("--seed",type=int,default=42); p.add_argument("--candidates",type=int,default=4)
    p.add_argument("--epochs",type=int,default=120); p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--lambda-rank",type=float,default=.2)
    return p.parse_args()

def candidate_splits(records,root,k):
    rows=[build_split(records,load_json(Path(root)/f"candidate{i}"/"description_map.json")["mapping"]) for i in range(k)]
    if any(x[0]!=rows[0][0] for x in rows): raise ValueError("K 个候选的样本 ID 或顺序不一致")
    return rows

def encode_candidates(rows,tok,enc,device):
    texts=rows[0][1]; values=list(texts)
    for row in rows: values.extend(row[2]); values.extend(row[3])
    emb=encode(values,tok,enc,device,32); n=len(texts); text=emb[:n]; pos=n; audio=[]; vision=[]
    for _ in rows:
        audio.append(emb[pos:pos+n]); pos+=n; vision.append(emb[pos:pos+n]); pos+=n
    return text,torch.stack(audio,1),torch.stack(vision,1),rows[0][4]

@torch.no_grad()
def evaluator_predictions(model,text,audio,vision,device):
    model.eval(); text,audio,vision=(x.to(device) for x in (text,audio,vision)); zero=torch.zeros_like(audio[:,0])
    direct=model(text,zero,zero)[0]
    candidates=torch.stack([model(text,audio[:,i],vision[:,i])[0] for i in range(audio.size(1))],1)
    return direct.cpu(),candidates.cpu()

class UtilityCritic(nn.Module):
    """根据可见文本、候选描述及预测变化，估计候选相对 Direct 的误差改善。"""
    def __init__(self,d,h=128):
        super().__init__(); block=lambda:nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h),nn.GELU())
        self.text,self.audio,self.vision=block(),block(),block()
        self.head=nn.Sequential(nn.Linear(h*3+5,h),nn.GELU(),nn.Dropout(.1),nn.Linear(h,h//2),nn.GELU(),nn.Linear(h//2,1))
    def forward(self,t,a,v,direct,candidate):
        t=self.text(t)[:,None].expand(-1,a.size(1),-1); a=self.audio(a); v=self.vision(v); delta=candidate-direct[:,None]
        numeric=torch.stack([direct[:,None].expand_as(candidate),candidate,delta,delta.abs(),direct[:,None]*candidate],-1)
        return self.head(torch.cat([t,a,v,numeric],-1)).squeeze(-1)

def rank_loss(pred,target):
    pg=pred[:,:,None]-pred[:,None,:]; tg=target[:,:,None]-target[:,None,:]; mask=tg.abs()>1e-4
    return torch.nn.functional.softplus(-tg.sign()[mask]*pg[mask]).mean() if mask.any() else pred.sum()*0

def choose(direct,candidates,utility,threshold):
    best,index=utility.max(1); selected=candidates.gather(1,index[:,None]).squeeze(1)
    return torch.where(best>threshold,selected,direct),index,best

def main():
    a=args(); device=torch.device(a.device); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    tr_rows=candidate_splits(load_json(a.train_json),a.train_map_root,a.candidates); va_rows=candidate_splits(load_json(a.valid_json),a.valid_map_root,a.candidates)
    tok=AutoTokenizer.from_pretrained(a.text_model,local_files_only=True); enc=AutoModel.from_pretrained(a.text_model,local_files_only=True).to(device).eval()
    for p in enc.parameters(): p.requires_grad_(False)
    tr=encode_candidates(tr_rows,tok,enc,device); va=encode_candidates(va_rows,tok,enc,device); del enc
    direct=DirectHead(tr[0].shape[-1]); direct.load_state_dict(torch.load(a.direct_checkpoint,map_location="cpu"))
    evaluator=CounterfactualResidualHead(direct,tr[0].shape[-1]); evaluator.load_state_dict(torch.load(a.residual_checkpoint,map_location="cpu")); evaluator.to(device)
    tr_d,tr_c=evaluator_predictions(evaluator,*tr[:3],device); va_d,va_c=evaluator_predictions(evaluator,*va[:3],device); del evaluator
    # utility>0 表示加入该描述后，绝对误差相对 Direct 下降。
    tr_u=(tr_d-tr[3]).abs()[:,None]-(tr_c-tr[3][:,None]).abs()
    groups=[sid.rsplit("_",1)[0] for sid in tr_rows[0][0]]; ug=sorted(set(groups)); random.Random(a.seed).shuffle(ug); dg=set(ug[:max(1,round(len(ug)*.2))])
    dev=torch.tensor([g in dg for g in groups]); fit=~dev
    critic=UtilityCritic(tr[0].shape[-1]).to(device); opt=torch.optim.AdamW(critic.parameters(),lr=a.lr,weight_decay=1e-4)
    x=tuple(z.to(device) for z in (*tr[:3],tr_d,tr_c,tr_u)); thresholds=(-1e9,-.05,-.02,0,.01,.02,.05,.1,1e9)
    best_mae,best_state,best_threshold=float("inf"),None,None
    for epoch in range(a.epochs):
        critic.train(); pred=critic(*x[:3],x[3],x[4]); loss=torch.nn.functional.smooth_l1_loss(pred[fit],x[5][fit])+a.lambda_rank*rank_loss(pred[fit],x[5][fit])
        opt.zero_grad(); loss.backward(); opt.step(); critic.eval()
        with torch.no_grad():
            u=critic(*x[:3],x[3],x[4]).cpu()
            for threshold in thresholds:
                selected,_,_=choose(tr_d[dev],tr_c[dev],u[dev],threshold); mae=(selected-tr[3][dev]).abs().mean().item()
                if mae<best_mae: best_mae,best_threshold,best_state=mae,threshold,copy.deepcopy(critic.state_dict())
        if epoch%20==0 or epoch==a.epochs-1: print(json.dumps({"epoch":epoch,"loss":float(loss),"internal_dev_mae":best_mae,"threshold":best_threshold}),flush=True)
    critic.load_state_dict(best_state); critic.eval()
    with torch.no_grad(): vu=critic(va[0].to(device),va[1].to(device),va[2].to(device),va_d.to(device),va_c.to(device)).cpu()
    selected,index,best=choose(va_d,va_c,vu,best_threshold); errors=(va_c-va[3][:,None]).abs(); oi=errors.argmin(1); wi=errors.argmax(1)
    oracle=va_c.gather(1,oi[:,None]).squeeze(1); worst=va_c.gather(1,wi[:,None]).squeeze(1)
    conditions={"direct":va_d,"candidate0":va_c[:,0],"candidate_mean":va_c.mean(1),"critic_select":selected,"oracle_utility":oracle,"worst_utility":worst}
    payload={"protocol":"train 按视频分组内部划分选择 critic 与阈值；官方 valid 仅最终评测","seed":a.seed,"threshold":best_threshold,"internal_dev_mae":best_mae,"selected_rate":float((best>best_threshold).float().mean()),"selection_matches_oracle":float((index==oi).float().mean()),"selection_counts":torch.bincount(index,minlength=a.candidates).tolist(),"conditions":{n:metrics(p,va[3]) for n,p in conditions.items()}}
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); torch.save(best_state,out/"utility_critic_best.pth")
    np.savez(out/"predictions.npz",label=va[3].numpy(),direct=va_d.numpy(),candidates=va_c.numpy(),selected=selected.numpy(),oracle=oracle.numpy(),predicted_utility=vu.numpy())
    (out/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps(payload,ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__": main()
