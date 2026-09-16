"""单句MELD协议测试：模式一致、无描述/历史泄漏、解析失败不冒充中性。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from minigpt4.datasets.datasets.meld_single import MELDSingleDataset,MODE_CONFIG
from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset
from minigpt4.tasks.meld_single_sft import parse_emotion,MELDSingleSFTTask
from minigpt4.tasks.meld_single_sft import MODE_DESCRIPTION_PREFIX
from minigpt4.models.minigpt_base import build_suffix_supervision_weights

assert MODE_CONFIG==MOSIImaginationDataset.MODE_CONFIG
path='/home/zy/mywork/MELD/single_sft_v1/train.json'
for mode in range(7):
    ds=MELDSingleDataset(path,mode,limit=1)
    ds.samples[0].update(utterance='UNIQUE_UTTERANCE',audio_description='SECRET_AUDIO',video_description='SECRET_VISUAL')
    sample=ds[0]; prompt=sample['instruction_input']
    assert 'SECRET_AUDIO' not in prompt and 'SECRET_VISUAL' not in prompt
    assert '### CONTEXT' not in prompt and 'emotion_cause' not in prompt
    assert ('UNIQUE_UTTERANCE' in prompt)==('text' in MODE_CONFIG[mode]['visible'])
    assert ('SECRET_AUDIO' in sample['answer'])==('audio' in MODE_CONFIG[mode]['target'])
    assert ('SECRET_VISUAL' in sample['answer'])==('vision' in MODE_CONFIG[mode]['target'])
    assert sample['audio_feature'].shape==sample['vision_feature'].shape==(1,1024)
    assert sample['classification_sft'] and 'sentiment' not in sample
assert parse_emotion('[Audio Description]: angry\n[Emotion]: neutral')==0
assert set(MODE_DESCRIPTION_PREFIX)==set(range(7))
for text in ['', 'neutral','[Emotion]: happy','[Emotion]: neutral\nextra','[Emotion]: joy\n[Emotion]: neutral']:
    assert parse_emotion(text)==-1,text
metrics=MELDSingleSFTTask().after_evaluation([{'emos_gt':0,'emos_pred':-1}], 'unit',0)
assert metrics['Accuracy']==0 and metrics['Weighted_F1']==0 and metrics['invalid_rate']==1

# 末尾情绪字段必须唯一命中，且描述 token 仍保持基础权重。
ids=torch.tensor([[10,11,20,21,22,99], [12,13,20,21,23,99]])
weights=build_suffix_supervision_weights(ids,[20,21],12.0)
assert weights.tolist()==[[1,1,12,12,12,12],[1,1,12,12,12,12]]
try:
    build_suffix_supervision_weights(torch.tensor([[20,21,20,21]]),[20,21],12.0)
    raise AssertionError('duplicate marker must fail')
except ValueError:
    pass
print('PASS: seven modes / no leakage / strict parser / invalid metrics / weighted emotion suffix')
