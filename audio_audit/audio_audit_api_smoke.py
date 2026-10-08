"""单条两遍音频审计：最多两次请求、无重试、不改原描述。"""
import base64,json,os,re
from pathlib import Path
from openai import OpenAI

root=Path('/home/zy/mywork/audio_audit')
for line in (root/'.env').read_text().splitlines():
    if line.strip() and not line.lstrip().startswith('#') and '=' in line:
        k,v=line.split('=',1);os.environ[k.strip()]=v.strip().strip('"').strip("'")
if os.environ.get('AUDIO_AUDIT_ALLOW_AUDIO_UPLOAD','').lower()!='true':raise RuntimeError('上传未授权')
if float(os.environ.get('AUDIO_AUDIT_MAX_COST_CNY','0'))<=0:raise RuntimeError('预算未配置')
out=root/'20261008-api-smoke';out.mkdir(exist_ok=True)
if (out/'requests.jsonl').exists():raise RuntimeError('已有请求记录，禁止重复付费；先查看结果')
rows=[json.loads(l) for l in (root/'20261008-a/audio_manifest.jsonl').open()]
row=next(r for r in rows if r['dataset']=='MOSI' and r['split']=='train' and r['status']=='decoded' and not r['flags'] and 2<=r['duration_seconds']<=6)
audio='data:audio/wav;base64,'+base64.b64encode(Path(row['audio_path']).read_bytes()).decode()
client=OpenAI(api_key=os.environ['DASHSCOPE_API_KEY'],base_url=os.environ['DASHSCOPE_BASE_URL'],max_retries=0,timeout=120)
def invoke(pass_no,prompt):
    with (out/'requests.jsonl').open('a') as f:f.write(json.dumps({'pass':pass_no,'sample_id':row['sample_id'],'status':'request_started'})+'\n')
    completion=client.chat.completions.create(model=os.environ['AUDIO_AUDIT_MODEL'],messages=[{'role':'user','content':[{'type':'input_audio','input_audio':{'data':audio,'format':'wav'}},{'type':'text','text':prompt}]}],modalities=['text'],stream=True,stream_options={'include_usage':True},max_tokens=1200)
    response='';usage=None
    for chunk in completion:
        if chunk.usage:usage=chunk.usage.model_dump()
        if chunk.choices:response+=chunk.choices[0].delta.content or ''
    clean=re.sub(r'^```(?:json)?\s*|\s*```$','',response.strip())
    record={'sample_id':row['sample_id'],'pass':pass_no,'response':response,'usage':usage}
    (out/f'pass{pass_no}_raw.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    payload=json.loads(clean)
    return payload
try:
    observation=invoke(1,'Listen to the audio. Describe only how the speaker speaks, not what is said. Do not transcribe, summarize words, or infer emotion labels or psychological states. Avoid inventing properties. Mark uncertainty; distinguish recording noise from roughness. Without a speaker baseline be cautious with absolute pitch/loudness. Return JSON with pitch, pitch_variation, loudness, loudness_variation, speaking_rate, rhythm_fluency, pauses, breathiness, roughness, uncertain_attributes (array), and audio_quality (good/limited/poor).')
    required=['pitch','pitch_variation','loudness','loudness_variation','speaking_rate','rhythm_fluency','pauses','breathiness','roughness','uncertain_attributes','audio_quality']
    if any(k not in observation for k in required):raise ValueError('Pass1 schema不完整')
    verification=invoke(2,'Audit this existing audio description against the original audio as primary evidence. The independent observations are supplementary, not ground truth. Split every description assertion into atomic claims. For each return attribute, claim, judgment (supported/uncertain/unsupported/over_interpreted), and reason. Do not use speech semantics or sentiment labels; pauses do not necessarily imply hesitation, low pitch does not prove sadness. Do not generate replacement descriptions. Return JSON with claims (array), scores (fidelity, hallucination, over_interpretation, coverage, affective_relevance: each integer0-2), decision (keep/revise/re_annotate/review), reason. Coverage should respect concise descriptions. Existing description: '+row['audio_description_old']+'\nIndependent observations: '+json.dumps(observation,ensure_ascii=False))
    if not isinstance(verification.get('claims'),list) or not verification['claims']:raise ValueError('Pass2缺少claims')
    for claim in verification['claims']:
        if claim.get('judgment') not in ['supported','uncertain','unsupported','over_interpreted']:raise ValueError('非法claim judgment')
    scores=verification.get('scores',{})
    if any(type(scores.get(k)) is not int or scores[k] not in [0,1,2] for k in ['fidelity','hallucination','over_interpretation','coverage','affective_relevance']):raise ValueError('非法评分')
    if verification.get('decision') not in ['keep','revise','re_annotate','review']:raise ValueError('非法决策')
    (out/'result.json').write_text(json.dumps({'sample':row,'observations':observation,'verification':verification,'note':'单模型两遍不是独立评审，需人工校准；费用须按第三方账单核实'},ensure_ascii=False,indent=2))
    print(json.dumps({'sample_id':row['sample_id'],'decision':verification['decision'],'scores':scores},ensure_ascii=False))
except Exception as e:
    # 不输出SDK异常正文，以免泄露请求内容/凭据；保留类型用于诊断。
    (out/'FAILED').write_text(type(e).__name__)
    print('AUDIT_FAILED_TYPE='+type(e).__name__)
    raise SystemExit(1)
