"""复用MOSI训练循环，只替换七分类评价；非法输出不默认归neutral。"""
import logging
import re
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,recall_score
from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_pretrain import MOSIPretrainTask
from minigpt4.datasets.datasets.meld_single import LABELS

MODE_DESCRIPTION_PREFIX = {
    0: '[Utterance]: ', 1: '[Utterance]: ',
    2: '[Audio Description]: ', 3: '[Visual Description]: ',
    4: '[Utterance]: ', 5: '[Utterance]: ',
    6: '[Audio Description]: ',
}


def parse_emotion(text):
    matches=re.findall(r'^\s*\[Emotion\]\s*:\s*([a-z]+)\s*$',text.strip(),re.M|re.I)
    # 精确标签、唯一字段、末尾行，防止从描述中的情绪词误解析答案。
    if len(matches)!=1 or not re.fullmatch(r'\s*\[Emotion\]\s*:\s*[a-z]+\s*',text.strip().splitlines()[-1],re.I):
        return -1
    return LABELS.index(matches[0].lower()) if matches[0].lower() in LABELS else -1


@registry.register_task('meld_single_sft')
class MELDSingleSFTTask(MOSIPretrainTask):
    @classmethod
    def setup_task(cls,cfg):
        task=super().setup_task(cfg)
        task.val_desc_max_new_tokens=int(
            cfg.run_cfg.get('val_desc_max_new_tokens',96)
        )
        if task.val_desc_max_new_tokens < 8:
            raise ValueError('val_desc_max_new_tokens must be >= 8')
        return task

    def valid_step(self,model,samples):
        # 两步都由同一模型自回归生成：先想象描述，再把该描述作为
        # 前缀生成情绪。前缀不含GT，避免teacher-forcing泄漏，同时保证协议字段完整。
        modes=[int(value) for value in samples['missing_mode']]
        description_prefixes=[MODE_DESCRIPTION_PREFIX[mode] for mode in modes]
        description_continuations=model.generate_from_samples(
            samples,max_new_tokens=self.val_desc_max_new_tokens,num_beams=1,do_sample=False,
            repetition_penalty=self.val_repetition_penalty,
            assistant_prefixes=description_prefixes)
        descriptions=[]
        for prefix,continuation in zip(description_prefixes,description_continuations):
            # 第一轮如果自行接出情绪字段，仅保留它之前的想象描述。
            descriptions.append(prefix+re.split(r'\n?\s*\[Emotion\]\s*:',continuation,1,
                                                flags=re.I)[0].strip())
        emotion_prefixes=[description.rstrip()+'\n[Emotion]: ' for description in descriptions]
        emotion_continuations=model.generate_from_samples(
            samples,max_new_tokens=8,num_beams=1,do_sample=False,
            repetition_penalty=1.0,assistant_prefixes=emotion_prefixes)
        generated=[prefix+continuation.strip() for prefix,continuation
                   in zip(emotion_prefixes,emotion_continuations)]
        return [dict(sample_id=samples['sample_id'][i],feature_id=samples['feature_id'][i],
                     missing_mode=int(samples['missing_mode'][i]),generated=text,
                     emos_pred=parse_emotion(text),emos_gt=int(samples['emotion'][i]),
                     gt_text=samples['answer'][i],
                     audio_description_valid=bool(samples['audio_description_valid'][i]),
                     video_description_valid=bool(samples['video_description_valid'][i]))
                for i,text in enumerate(generated)]

    def after_evaluation(self,val_result,split_name,epoch):
        if not val_result: raise ValueError('空评测结果')
        gt=[r['emos_gt'] for r in val_result]; pred=[r['emos_pred'] for r in val_result]
        labels=list(range(7))
        weighted=float(f1_score(gt,pred,labels=labels,average='weighted',zero_division=0))
        metrics=dict(Accuracy=float(accuracy_score(gt,pred)),Weighted_F1=weighted,
                     Macro_F1=float(f1_score(gt,pred,labels=labels,average='macro',zero_division=0)),
                     UAR=float(recall_score(gt,pred,labels=labels,average='macro',zero_division=0)),
                     invalid_rate=float(np.mean(np.array(pred)<0)),n_samples=len(gt),agg_metrics=weighted)
        recalls=recall_score(gt,pred,labels=labels,average=None,zero_division=0)
        metrics.update({'Recall_'+name:float(value) for name,value in zip(LABELS,recalls)})
        logging.info('[%s] Epoch %s Results: %s',split_name,epoch,metrics)
        return metrics
