"""音频审计A：冻结版本、WAV对齐/解码/哈希及文本风险统计，不改原数据。"""
import argparse,collections,hashlib,json,re,shutil
from pathlib import Path
import numpy as np
import soundfile as sf

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    frozen=out/'frozen';frozen.mkdir(exist_ok=True)
    versions=[];stats={};descriptions=collections.defaultdict(list);hashes=collections.defaultdict(list)
    for script in ['process_audio.py','process_audio_sims.py']:
        path=Path('/home/zy/mywork/facial_vocal')/script
        shutil.copy2(path,frozen/script);versions.append({'path':str(path),'sha256':digest(path)})
    with (out/'audio_manifest.jsonl').open('w') as stream:
        for name,folder in [('MOSI','cmumosi-process'),('MOSEI','MOSEI'),('CH-SIMS','SIMS')]:
            for split in ['train','valid','test']:
                root=Path('/home/zy/mywork')/folder;path=root/split/(split+'.json')
                shutil.copy2(path,frozen/(name+'-'+split+'.json'));versions.append({'path':str(path),'sha256':digest(path)})
                rows=json.loads(path.read_text());counts=collections.Counter();lengths=[]
                for row in rows:
                    key=row['id'];desc=str(row.get('audio_description',''));audio=root/split/(split+'audio')/(key+'.wav')
                    flags=[];words=len(re.findall(r'\b\w+\b',desc));lengths.append(words)
                    if not desc.strip():flags.append('empty_description')
                    if re.match(r'\s*(ERROR|Traceback|Exception)\b',desc,re.I):flags.append('error_description')
                    if re.search(r'[\u4e00-\u9fff]',desc) and re.search(r'[A-Za-z]',desc):flags.append('mixed_language')
                    if re.search(r'\b(sad|angry|happy|nervous|tired|hesitan\w*|excited|not paying|suggest\w*|indicat\w*)\b',desc,re.I):flags.append('interpretation_keyword_candidate')
                    record={'dataset':name,'split':split,'sample_id':key,'audio_path':str(audio),'audio_description_old':desc,'description_words':words,'flags':flags}
                    descriptions[desc.strip()].append(name+'/'+split+'/'+key)
                    try:
                        wave,sr=sf.read(audio,dtype='float32',always_2d=True)
                        record.update(duration_seconds=len(wave)/sr,sample_rate=sr,channels=wave.shape[1],audio_sha256=digest(audio))
                        if not len(wave):flags.append('empty_audio')
                        if not np.isfinite(wave).all():flags.append('nonfinite_audio')
                        if not np.any(wave):flags.append('silent_audio')
                        hashes[record['audio_sha256']].append(name+'/'+split+'/'+key)
                        record['status']='decoded'
                    except Exception as e:
                        record.update(status='audio_error',error=type(e).__name__+': '+str(e));flags.append('audio_error')
                    counts.update(flags);counts['samples']+=1
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                stats[name+'/'+split]={'counts':dict(counts),'words_min_median_max':[min(lengths),float(np.median(lengths)),max(lengths)]}
                print(name,split,stats[name+'/'+split],flush=True)
    report={'strata':stats,'duplicate_descriptions':{k:v for k,v in descriptions.items() if len(v)>1},'identical_audio_hash_groups':[v for v in hashes.values() if len(v)>1],'note':'关键词仅筛查候选，不能据此判定幻觉；相同描述或WAV哈希也不自动等于泄漏。'}
    (out/'basic_statistics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (out/'versions.json').write_text(json.dumps(versions,indent=2))
    (out/'COMPLETED').touch()

if __name__=='__main__':main()
