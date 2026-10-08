"""使用原始特征集验证六个字段，不启动Qwen2-Audio或修改标注。"""
import json,random,math
from pathlib import Path
import opensmile
root=Path('/home/zy/mywork/audio_audit/20261008-a')
rows=[json.loads(line) for line in (root/'audio_manifest.jsonl').open()]
random.seed(42)
# 只选MOSI train，保持与用户确认的原始描述来源一致。
sample=random.sample([r for r in rows if r['dataset']=='MOSI' and r['split']=='train' and r['status']=='decoded'],20)
smile=opensmile.Smile(feature_set=opensmile.FeatureSet.ComParE_2016,feature_level=opensmile.FeatureLevel.Functionals)
fields={'pitch_mean':'F0final_sma_amean','pitch_std':'F0final_sma_stddevNorm','loudness_mean':'Loudness_sma3_amean','loudness_std':'Loudness_sma3_stddevNorm','hnr':'HNRdBACF_sma3nz_amean','spectral_flux':'spectralFlux_sma3_amean'}
records=[]
for row in sample:
    try:
        frame=smile.process_file(row['audio_path']).iloc[0]
        values={k:float(frame[v]) if v in frame.index and math.isfinite(float(frame[v])) else None for k,v in fields.items()}
        records.append({'sample_id':row['sample_id'],'audio_path':row['audio_path'],'values':values,'missing_columns':[v for v in fields.values() if v not in frame.index]})
    except Exception as e:records.append({'sample_id':row['sample_id'],'error':str(e)})
report={'opensmile_version':opensmile.__version__,'feature_set':'ComParE_2016','feature_level':'Functionals','field_names':fields,'records':records,'null_counts':{k:sum(r.get('values',{}).get(k) is None for r in records) for k in fields},'note':'重新提取仅说明当前代码环境，不等于历史缓存；声学统计不能单独判定心理状态。'}
(root/'opensmile_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
anomalies=[r for r in rows if any(f in r['flags'] for f in ['error_description','audio_error','silent_audio','nonfinite_audio','empty_description'])]
(root/'pipeline_anomalies.json').write_text(json.dumps(anomalies,ensure_ascii=False,indent=2))
print(json.dumps({'sample_count':len(records),'null_counts':report['null_counts'],'pipeline_anomaly_count':len(anomalies)},ensure_ascii=False))
