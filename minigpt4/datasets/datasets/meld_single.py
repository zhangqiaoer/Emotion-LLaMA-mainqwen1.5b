"""与MOSI SPI-SFT一致的单句输入：特征可见，真实描述只用于监督。"""
import json
import torch
from torch.utils.data import Dataset

LABELS = ['neutral','joy','sadness','anger','fear','disgust','surprise']
MODE_CONFIG = {
    0: dict(visible=['text','audio','vision'],target=['text','audio','vision']),
    1: dict(visible=['audio','vision'],target=['text']),
    2: dict(visible=['text','vision'],target=['audio']),
    3: dict(visible=['text','audio'],target=['vision']),
    4: dict(visible=['vision'],target=['text','audio']),
    5: dict(visible=['audio'],target=['text','vision']),
    6: dict(visible=['text'],target=['audio','vision']),
}


class MELDSingleDataset(Dataset):
    def __init__(self,path,missing_mode,limit=0):
        self.samples=json.load(open(path,encoding='utf-8'))
        self.missing_mode=int(missing_mode)
        if self.missing_mode not in MODE_CONFIG: raise ValueError('非法missing_mode')
        if limit: self.samples=self.samples[:int(limit)]

    def __len__(self): return len(self.samples)

    @staticmethod
    def feature(path):
        x=torch.load(path,map_location='cpu',weights_only=True)
        if x.ndim != 2 or x.shape[-1] != 1024 or not torch.isfinite(x).all():
            raise ValueError(f'非法特征：{path}')
        # 与MOSI相同的utterance-level mean pooling，不增加编码器或额外token。
        return x.float().mean(dim=0,keepdim=True)

    def __getitem__(self,idx):
        s=self.samples[idx]; cfg=MODE_CONFIG[self.missing_mode]
        visible,target=cfg['visible'],cfg['target']
        fields={'text':'[Utterance]','audio':'[Audio Description]','vision':'[Visual Description]'}
        contents={'text':s['utterance'],'audio':s['audio_description'],'vision':s['video_description']}
        inputs=[]
        if 'text' in visible: inputs.append('[Input Utterance]: '+s['utterance'])
        for key,title in [('audio','Audio'),('vision','Visual')]:
            value='<Feature Tensor Provided>' if key in visible else '[Missing - Infer from available modalities]'
            inputs.append(f'[{title} Input]: {value}')
        core=('Reconstruct the descriptions for ALL modalities (Text, Audio, Vision) based on the input features.'
              if self.missing_mode==0 else f'Imagine and generate the MISSING descriptions for: {", ".join(target)}.')
        instruction=(f'### Task: {core}\nOutput only these fields in this exact order: '
                     +', '.join([fields[k] for k in target]+['[Emotion]'])+'.\n'
                     +'Do not output explanations, role names, task text, examples, or any extra fields.\n'
                     +'Generate the requested semantic descriptions in English.\nThen output [Emotion] as the final line, '
                     +'using exactly one of: '+', '.join(LABELS)+'.')
        # test缺描述时只省略对应参考字段，绝不制造伪GT；分类评价仍保留全部样本。
        desc='\n'.join(f'{fields[k]}: {contents[k]}' for k in target if contents[k])
        answer=(desc+'\n' if desc else '')+'[Emotion]: '+s['emotion']
        return dict(instruction_input='### INSTRUCTION:\n'+instruction+'\n\n### INPUTS:\n'+'\n'.join(inputs)+'\n\n### OUTPUT:',
                    answer=answer,description_answer=desc,gt_description_answer=desc,
                    sample_id=s['id'],feature_id=s['feature_id'],missing_mode=self.missing_mode,
                    emotion=LABELS.index(s['emotion']),emotion_name=s['emotion'],
                    classification_sft=True,
                    audio_description_valid=s['audio_description_valid'],video_description_valid=s['video_description_valid'],
                    audio_feature=self.feature(s['audio_feature_path']),vision_feature=self.feature(s['video_feature_path']))
