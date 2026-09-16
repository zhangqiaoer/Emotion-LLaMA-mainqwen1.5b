"""复用MOSI训练循环，只替换七分类评价；非法输出不默认归neutral。"""
import logging
import re
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,recall_score
from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_pretrain import MOSIPretrainTask
from minigpt4.datasets.datasets.meld_single import LABELS


def parse_emotion(text):
    matches=re.findall(r'^\s*\[Emotion\]\s*:\s*([a-z]+)\s*$',text.strip(),re.M|re.I)
    # 精确标签、唯一字段、末尾行，防止从描述中的情绪词误解析答案。
    if len(matches)!=1 or not re.fullmatch(r'\s*\[Emotion\]\s*:\s*[a-z]+\s*',text.strip().splitlines()[-1],re.I):
        return -1
    return LABELS.index(matches[0].lower()) if matches[0].lower() in LABELS else -1


@registry.register_task('meld_single_sft')
class MELDSingleSFTTask(MOSIPretrainTask):
    def valid_step(self,model,samples):
        # 分类评测不对不完整test描述计算误导性的teacher-forced loss。
        generated=model.generate_from_samples(samples,max_new_tokens=self.val_max_new_tokens,
            num_beams=1,do_sample=False,repetition_penalty=self.val_repetition_penalty)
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
