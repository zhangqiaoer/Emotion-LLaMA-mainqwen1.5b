#!/usr/bin/env python3
"""m2/m3：冻结可见模态 Direct，训练带反事实约束的描述残差。"""

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_mosi_sphf_pilot import encode
from run_visible_modality_flat_pilot import DirectVisibleHead, evaluate, load_split


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-json",required=True); p.add_argument("--valid-json",required=True)
    p.add_argument("--mapping",required=True); p.add_argument("--train-visible-dir",required=True); p.add_argument("--valid-visible-dir",required=True)
    p.add_argument("--mode",type=int,choices=[2,3],required=True); p.add_argument("--text-model",required=True)
    p.add_argument("--direct-checkpoint",required=True); p.add_argument("--output-dir",required=True); p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=42); p.add_argument("--epochs",type=int,default=80); p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--lr",type=float,default=5e-4); p.add_argument("--lambda-cf",type=float,default=0.2); p.add_argument("--cf-margin",type=float,default=0.02); p.add_argument("--lambda-residual",type=float,default=0.01)
    return p.parse_args()


class VisibleCFResidual(nn.Module):
    """描述残差采用内容差分，零描述时严格返回冻结 Direct 预测。"""
    def __init__(self,direct,text_dim,visible_dim,hidden=256):
        super().__init__(); self.direct=direct
        for p in direct.parameters(): p.requires_grad_(False)
        self.text=nn.Sequential(nn.LayerNorm(text_dim),nn.Linear(text_dim,hidden),nn.GELU())
        self.visible=nn.Sequential(nn.LayerNorm(visible_dim),nn.Linear(visible_dim,hidden),nn.GELU())
        self.desc=nn.Sequential(nn.LayerNorm(text_dim),nn.Linear(text_dim,hidden),nn.GELU())
        self.residual=nn.Sequential(nn.Linear(hidden*3,hidden),nn.GELU(),nn.Dropout(.1),nn.Linear(hidden,1))
        self.gate=nn.Sequential(nn.Linear(hidden*3,hidden),nn.GELU(),nn.Dropout(.1),nn.Linear(hidden,1))
        nn.init.zeros_(self.residual[-1].weight); nn.init.zeros_(self.residual[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.constant_(self.gate[-1].bias,-2.)
    def features(self,t,v,d): return torch.cat([self.text(t),self.visible(v),self.desc(d)],-1)
    def forward(self,t,v,d):
        self.direct.eval()
        with torch.no_grad(): base=self.direct(t,v,d)
        f=self.features(t,v,d); z=self.features(t,v,torch.zeros_like(d))
        delta=self.residual(f).squeeze(-1)-self.residual(z).squeeze(-1)
        effect=torch.sigmoid(self.gate(f).squeeze(-1))*delta
        return base+effect,base,effect


@torch.no_grad()
def infer(model,t,v,d,y,device):
    model.eval(); pred,base,effect=model(t.to(device),v.to(device),d.to(device))
    row=evaluate(pred.cpu(),y); row["mean_abs_residual"]=float(effect.abs().mean()); return row,pred.cpu()


def main():
    a=parse_args(); device=torch.device(a.device); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    mapping=json.loads(Path(a.mapping).read_text(encoding="utf-8"))["mapping"]
    tr_raw=load_split(a.train_json,mapping,a.train_visible_dir,a.mode); va_raw=load_split(a.valid_json,mapping,a.valid_visible_dir,a.mode)
    tok=AutoTokenizer.from_pretrained(a.text_model,local_files_only=True); enc=AutoModel.from_pretrained(a.text_model,local_files_only=True).to(device).eval()
    texts=tr_raw[1]+tr_raw[2]+va_raw[1]+va_raw[2]; emb=encode(texts,tok,enc,device,a.batch_size); del enc
    n1,n2,n3,n4=map(len,(tr_raw[1],tr_raw[2],va_raw[1],va_raw[2])); tr=(emb[:n1],tr_raw[3],emb[n1:n1+n2],tr_raw[4]); s=n1+n2; va=(emb[s:s+n3],va_raw[3],emb[s+n3:s+n3+n4],va_raw[4])
    direct=DirectVisibleHead(tr[0].shape[1],tr[1].shape[1]); direct.load_state_dict(torch.load(a.direct_checkpoint,map_location="cpu"))
    model=VisibleCFResidual(direct,tr[0].shape[1],tr[1].shape[1]).to(device)
    gen=torch.Generator().manual_seed(a.seed); order=torch.randperm(len(tr[3]),generator=gen); dn=max(1,round(len(tr[3])*.1)); di,ti=order[:dn],order[dn:]
    loader=DataLoader(TensorDataset(*(x[ti] for x in tr)),batch_size=a.batch_size,shuffle=True,generator=gen)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr,weight_decay=1e-4); best=float("inf"); state=None
    for epoch in range(a.epochs):
        model.train(); losses=[]
        for t,v,d,y in loader:
            t,v,d,y=(x.to(device) for x in (t,v,d,y)); correct,_,effect=model(t,v,d); perm=torch.roll(torch.arange(len(y),device=device),1); shuffled,_,_=model(t,v,d[perm])
            ec=torch.abs(correct-y); es=torch.abs(shuffled-y)
            loss=torch.nn.functional.smooth_l1_loss(correct,y)+a.lambda_cf*torch.relu(a.cf_margin+ec-es).mean()+a.lambda_residual*effect.square().mean()
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        model.eval()
        with torch.no_grad(): pred,_,_=model(tr[0][di].to(device),tr[1][di].to(device),tr[2][di].to(device)); mae=torch.mean(torch.abs(pred-tr[3][di].to(device))).item()
        if mae<best: best,state=mae,copy.deepcopy(model.state_dict())
        if epoch%10==0 or epoch==a.epochs-1: print(json.dumps({"epoch":epoch,"dev_mae":mae,"loss":float(np.mean(losses))}),flush=True)
    model.load_state_dict(state); controls={"correct":va[2],"zero":torch.zeros_like(va[2])}
    for seed in (42,111,1111): perm=torch.randperm(len(va[3]),generator=torch.Generator().manual_seed(seed)); controls[f"shuffle_{seed}"]=va[2][perm]
    rows=[]; predictions={"label":va[3].numpy()}
    for name,d in controls.items(): row,pred=infer(model,va[0],va[1],d,va[3],device); row["control"]=name; rows.append(row); predictions[name]=pred.numpy(); print(json.dumps(row),flush=True)
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); torch.save(state,out/"cf_residual_best.pth"); np.savez(out/"predictions.npz",**predictions)
    (out/"metrics.json").write_text(json.dumps({"mode":a.mode,"seed":a.seed,"lambda_cf":a.lambda_cf,"internal_dev_mae":best,"results":rows},ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__": main()
