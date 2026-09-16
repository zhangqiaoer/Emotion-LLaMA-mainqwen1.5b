"""构建单句MELD固定清单：不改原始数据，显式记录零基/一基映射和排除原因。"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/home/zy/mywork/MELD')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.output)
    if out.exists():
        raise FileExistsError(f'固定清单目录已存在，禁止覆盖：{out}')
    norm = lambda x: re.sub(r'[^a-z0-9]', '', x.lower())
    payloads, audit = {}, {'protocol': 'single_utterance_complete_train_dev_full_test_v1', 'splits': {}}
    labels = ['neutral', 'joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise']
    for split, source, fs in [('train','train','train'), ('valid','val','valid'), ('test','test','test')]:
        csv_path = root / {'train':'train_sent_emo.csv','valid':'dev_sent_emo.csv','test':'test_sent_emo.csv'}[split]
        audio_path = root/'audio_desc'/f'{source}_numerical_rewritten.json'
        visual_path = root/'AU_desc'/f'au_description_{source}.json'
        mapping_path = root/f'{source}_final.json'
        rows = list(csv.DictReader(csv_path.open(encoding='utf-8-sig')))
        audio, visual = json.loads(audio_path.read_text()), json.loads(visual_path.read_text())
        mapping = {(int(c['conversation_id']),int(t['turn_id'])):t for c in json.loads(mapping_path.read_text()) for t in c['turns']}
        kept, excluded, seen = [], [], set()
        for row in rows:
            d,u = int(row['Dialogue_ID']),int(row['Utterance_ID'])
            sid, fid = f'dia{d}utt{u}',f'dia{d+1}utt{u+1}'
            if sid in seen:
                raise ValueError(f'重复官方ID：{split}/{sid}')
            seen.add(sid)
            target = mapping.get((d+1,u+1))
            if target and norm(target['utterance']) != norm(row['Utterance']):
                raise ValueError(f'文本映射不一致：{split}/{sid}')
            if row['Emotion'] not in labels:
                raise ValueError(f'非法标签：{row["Emotion"]}')
            reasons = []
            paths = {}
            for modality in ['audio','video']:
                p = root/'features'/f'{modality}_{fs}'/f'{fid}.pt'
                paths[modality] = str(p)
                if not p.is_file():
                    reasons.append(f'missing_{modality}_feature')
                else:
                    x = torch.load(p, map_location='cpu', weights_only=True)
                    if not isinstance(x,torch.Tensor) or x.ndim != 2 or x.shape[1] != 1024 or x.shape[0] < 1 or not torch.isfinite(x).all():
                        raise ValueError(f'特征维度/有限性不合格：{p}')
            ad, vd = audio.get(fid+'.wav','').strip(),visual.get(sid,'').strip()
            if not ad: reasons.append('missing_audio_description')
            if not vd: reasons.append('missing_visual_description')
            if split != 'test' and reasons:
                excluded.append({'sample_id':sid,'feature_id':fid,'reasons':reasons})
                continue
            if split == 'test' and any('feature' in r for r in reasons):
                raise ValueError(f'全量test存在缺失特征：{sid}')
            kept.append({'id':sid,'feature_id':fid,'utterance':row['Utterance'],
                         'emotion':row['Emotion'],'audio_description':ad,'video_description':vd,
                         'audio_feature_path':paths['audio'],'video_feature_path':paths['video'],
                         'audio_description_valid':bool(ad),'video_description_valid':bool(vd)})
        payloads[split] = kept
        audit['splits'][split] = {'official':len(rows),'included':len(kept),'excluded':excluded,
            'sources':{str(p):digest(p) for p in [csv_path,audio_path,visual_path,mapping_path]}}
    expected = {'train':9750,'valid':1081,'test':2610}
    assert {s:len(v) for s,v in payloads.items()} == expected, '覆盖数量变动，需重新审计'
    out.mkdir(parents=True)
    for split, rows in payloads.items():
        p=out/f'{split}.json'
        p.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
        audit['splits'][split]['manifest_sha256']=digest(p)
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(out),'counts':expected},ensure_ascii=False))


if __name__ == '__main__':
    main()
