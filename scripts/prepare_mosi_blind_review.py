"""生成100条train盲审清单，评分真值单独保存且不进入审阅表。"""
import json,random
from pathlib import Path
root=Path('/home/zy/mywork/cmumosi-process');rows=json.loads((root/'train/train.json').read_text());random.seed(42)
groups={s:[r for r in rows if (float(r['label']['sentiment_score'])>0)-(float(r['label']['sentiment_score'])<0)==s] for s in [-1,0,1]}
selected=sum([random.sample(groups[s],n) for s,n in [(-1,35),(0,30),(1,35)]],[]);random.shuffle(selected)
review=[];key=[]
for i,r in enumerate(selected):
    a=root/'train/trainaudio'/(r['id']+'.wav');v=root/'train/trainvideo'/(r['id']+'.mp4')
    review.append({'review_id':i+1,'sample_id':r['id'],'audio_path':str(a),'video_path':str(v),'audio_exists':a.is_file(),'video_exists':v.is_file(),'audio_description':r['audio_description'],'video_description':r['video_description'],'audio_supported_0_2':None,'vision_supported_0_2':None,'unsupported_detail':None,'repetition':None,'task_relevance_0_2':None,'reviewer_notes':''})
    key.append({'review_id':i+1,'score':r['label']['sentiment_score']})
out=Path('/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/qwen35-description-diagnostics/blind-review');out.mkdir(parents=True,exist_ok=True)
(out/'review_without_labels.json').write_text(json.dumps(review,ensure_ascii=False,indent=2));(out/'private_sampling_key.json').write_text(json.dumps(key,indent=2))
print(json.dumps({'n':len(review),'missing_audio':sum(not r['audio_exists'] for r in review),'missing_video':sum(not r['video_exists'] for r in review),'directory':str(out)}))
