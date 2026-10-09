"""固定权重的描述干预：生成/Oracle/Shuffle，及生成长度对照。"""
import argparse,json,random,re
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from train_qwen35_prompt_trial import Classifier,category
from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset

p=argparse.ArgumentParser();p.add_argument('--condition',choices=['generated','audio_shuffled'],required=True);p.add_argument('--tokens',type=int,default=160);p.add_argument('--output',required=True);a=p.parse_args()
random.seed(42);torch.manual_seed(42)
root=Path('/home/zy/mywork/cmumosi-process')
d=MOSIImaginationDataset(jsonl_path=str(root/'valid/valid.json'),missing_mode=3,audio_feat_dir=str(root/'feature/validaudio'),vision_feat_dir=str(root/'feature/validvideo'),include_sentiment_in_answer=False,use_dynamic_spi_prompt=True,preserve_temporal_features=True,generation_target_type='description_only')
model=Classifier('/home/zy/mywork/pretrainedModels/Qwen3.5-2B').cuda()
ck=Path('/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/qwen35-prompt-trial/description-mode3/checkpoint_best.pth')
state=torch.load(ck,map_location='cpu',weights_only=True)
expected={n for n,p in model.named_parameters() if p.requires_grad}
assert expected==set(state), 'checkpoint trainable parameters mismatch'
model.load_state_dict(state,strict=False);model.eval()
rows=json.loads((root/'valid/valid.json').read_text()); permutation=list(range(len(rows)));random.shuffle(permutation)
# 保证每个shuffle目标来自其他样本，不允许原样本偶然保留。
for i,j in enumerate(permutation):
    if i==j:
        k=(i+1)%len(rows);permutation[i],permutation[k]=permutation[k],permutation[i]
records=[]
with torch.no_grad():
    for i,b in enumerate(DataLoader(d,batch_size=1,collate_fn=d.collater)):
        # 保持原样本文本和Target，只替换另一条样本的音频及有效长度mask。
        if a.condition=='audio_shuffled':
            other=d.collater([d[permutation[i]]])
            b['audio_feature']=other['audio_feature']
            b['audio_attn_mask']=other['audio_attn_mask']
        emb,mask,_=model.inputs(b,False);prefix=''
        if a.condition in ['oracle','shuffled']:
            row=rows[i if a.condition=='oracle' else permutation[i]]
            prefix='Imagined Audio Description: '+row['audio_description']+'\nImagined Visual Description: '+row['video_description']+'\nSentiment Category: '
            ids=model.tokenizer(prefix,add_special_tokens=False,return_tensors='pt').input_ids.cuda()
            emb=torch.cat([emb,model.llm.get_input_embeddings()(ids)],dim=1)
            mask=torch.cat([mask,torch.ones_like(ids)],dim=1)
        # 音频对照两组均须完整生成描述和类别，统一160token预算。
        out=model.llm.generate(inputs_embeds=emb,attention_mask=mask,max_new_tokens=a.tokens,do_sample=False,use_cache=True,pad_token_id=model.tokenizer.pad_token_id,eos_token_id=model.tokenizer.convert_tokens_to_ids('<|im_end|>'))
        text=model.tokenizer.decode(out[0],skip_special_tokens=True)
        match=re.search(r'Sentiment Category:\s*(Negative|Neutral|Positive)\b',prefix+text,re.I)
        records.append({'sample_id':b['sample_id'][0],'condition':a.condition,'source_id':rows[i if a.condition=='oracle' else permutation[i]]['id'] if prefix else None,'generated':text,'generated_tokens':len(out[0]),'hit_length_limit':len(out[0])==(a.tokens if not prefix else 16),'predicted':match.group(1).title() if match else 'Invalid','target':category(float(b['sentiment'][0]))})
        if i%25==0: print(f'{a.condition} {i}/{len(d)}',flush=True)
gold=[r['target'] for r in records];pred=[r['predicted'] for r in records]
cm=confusion_matrix(gold,pred,labels=['Negative','Neutral','Positive','Invalid'])
metrics={'accuracy':accuracy_score(gold,pred),'macro_f1':f1_score(gold,pred,labels=['Negative','Neutral','Positive'],average='macro',zero_division=0),'weighted_f1':f1_score(gold,pred,average='weighted',zero_division=0),'invalid_rate':pred.count('Invalid')/len(pred),'neutral_recall':float(cm[1,1]/cm[1].sum()),'confusion_matrix':cm.tolist(),'length_limit_count':sum(r['hit_length_limit'] for r in records)}
Path(a.output).write_text(json.dumps({'checkpoint':str(ck),'condition':a.condition,'tokens':a.tokens,'metrics':metrics,'records':records},ensure_ascii=False,indent=2));print(json.dumps(metrics),flush=True)
