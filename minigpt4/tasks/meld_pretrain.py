from minigpt4.common.registry import registry
from minigpt4.tasks.base_task import BaseTask
from minigpt4.datasets.data_utils import prepare_sample
import math
import torch
import logging
from minigpt4.common.logger import MetricLogger, SmoothedValue


import re
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import score as bert_score

from sklearn.metrics import accuracy_score, f1_score

@registry.register_task("meld_pretrain")
class MELDPretrainTask(BaseTask):
    """
    用于多模态情感 / 模态缺失实验的 Task
    - 不依赖 image_id / answer
    - 只打印 loss
    """

    def train_step(self, model, samples):
        outputs = model(samples)
        # 你之前已经确认用 loss
        loss = outputs["loss"]
        #print(outputs["loss"],"gen_loss:", outputs["gen_loss"],"emos_loss:", outputs["emos_loss"])
        return loss

    def _train_inner_loop(
        self,
        epoch,
        iters_per_epoch,
        model,
        data_loader,
        optimizer,
        lr_scheduler,
        scaler=None,
        start_iters=None,
        log_freq=50,
        cuda_enabled=False,
        accum_grad_iters=1,
    ):
        use_amp = scaler is not None

        if not hasattr(data_loader, "__next__"):
            data_loader = iter(data_loader)

        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        metric_logger.add_meter("loss", SmoothedValue(window_size=1, fmt="{value:.4f}"))

        logging.info(f"Start MELD training epoch {epoch}")
        header = f"MELD Train Epoch [{epoch}]"

        for i in metric_logger.log_every(range(iters_per_epoch), log_freq, header):
            samples = next(data_loader)
            samples = prepare_sample(samples, cuda_enabled=cuda_enabled)

            samples.update(
                {
                    "epoch": epoch,
                    "num_iters_per_epoch": iters_per_epoch,
                    "iters": i,
                }
            )

            lr_scheduler.step(cur_epoch=epoch, cur_step=i)

            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = self.train_step(model, samples)

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (i + 1) % accum_grad_iters == 0:
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()

            metric_logger.update(loss=loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        metric_logger.synchronize_between_processes()
        logging.info("Averaged stats: " + str(metric_logger.global_avg()))

        return {
            k: "{:.6f}".format(meter.global_avg)
            for k, meter in metric_logger.meters.items()
        }


    def valid_step(self, model, samples):
        # 1️⃣ forward 计算验证 loss
        outputs = model(samples)
        loss_val = float(outputs["loss"].detach().item())

        # 2️⃣ 生成包含[描述]和[情感]的完整文本
        generated = model.generate_from_samples(
            samples,
            max_new_tokens=256,
            num_beams=1,
            do_sample=False
        )

        results = []
        # 情感映射表 (确保 ID 0 是 neutral)
        emotion2id = {
            "neutral": 0, "joy": 1, "sad": 2, "angry": 3, 
            "fear": 4, "disgusted": 5, "surprised": 6
        }
        # 默认值设定
        DEFAULT_LABEL = "neutral"
        DEFAULT_ID = emotion2id[DEFAULT_LABEL]

        for i in range(len(generated)):
            gen_text = generated[i]
            
            # --- 核心提取逻辑 ---
            pred_id = DEFAULT_ID  # 初始值设为默认(neutral)
            
            # 使用正则尝试匹配 [Emotion]: 后面跟随的单词
            match = re.search(r"\[Emotion\]:\s*(\w+)", gen_text, re.IGNORECASE)
            
            if match:
                pred_label = match.group(1).lower()
                # 如果匹配到的单词在字典里，则更新 ID；否则保持默认 neutral
                if pred_label in emotion2id:
                    pred_id = emotion2id[pred_label]
                else:
                    # 这种情况属于模型生成了非法的情绪词（如 happy 而非 joy）
                    pass 
            else:
                # 这种情况属于模型根本没有生成 [Emotion] 标签
                pass

            ite = {
                "loss": loss_val,
                "generated": gen_text,
                "gt_text": samples["answer"][i], 
                "emos_pred": pred_id, # 此时 pred_id 绝不会是 -1
                "emos_gt": samples["emotion"][i].item() 
            }
            results.append(ite)
            
        return results

    def after_evaluation(self, val_result, split_name, epoch):
        if not val_result:
            logging.warning("No validation results to evaluate.")
            return {"agg_metrics": 0.0}

        losses = []
        generated = []
        gt = []
        emos_pred_list = []
        emos_gt_list = []

        for item in val_result:
            losses.append(item["loss"])
            generated.append(item["generated"])
            gt.append(item["gt_text"])
            emos_pred_list.append(item["emos_pred"]) 
            emos_gt_list.append(item["emos_gt"])

        # ====== 1️⃣ Loss & PPL ======
        mean_loss = sum(losses) / len(losses)
        try:
            ppl = math.exp(mean_loss)
        except OverflowError:
            ppl = float("inf")

        # ====== 2️⃣ 计算指标 ======
        # 现在的 emos_pred_list 包含的是 0-6 的 ID，如果没有提取到，默认就是 0
        bleu = self.compute_bleu(generated, gt)
        rouge = self.compute_rouge(generated, gt)
        bertscore = self.compute_bertscore(generated, gt)
        
        # 这里的准确率和 F1 将会反映“默认归为 neutral”后的性能
        emotion_acc = self.compute_emotion_acc(emos_pred_list, emos_gt_list)
        emotion_f1 = self.compute_emotion_f1(emos_pred_list, emos_gt_list)

        # ====== 3️⃣ 打印日志 ======
        logging.info(
            f"[{split_name}] Epoch {epoch} | "
            f"Loss: {mean_loss:.4f} | PPL: {ppl:.2f} | "
            f"BLEU: {bleu:.4f} | ROUGE: {rouge:.4f} | BERTScore: {bertscore:.4f} | "
            f"Emotion Acc: {emotion_acc:.4f} | Emotion F1: {emotion_f1:.4f}"
        )

        return {
            "val_loss": mean_loss,
            "ppl": ppl,
            "bleu": bleu,
            "rouge": rouge,
            "bertscore": bertscore,
            "emotion_acc": emotion_acc,
            "emotion_f1": emotion_f1,
            "agg_metrics": emotion_f1 # 建议用 F1 或 Acc 作为选 Best Model 的指标，因为这是你主要关心的任务
        }
   



    def compute_bleu(self, generated, gt):
        
        if not generated or not gt:
            return 0.0
        smoothie = SmoothingFunction().method1
        scores = []
        for g, t in zip(generated, gt):
            if not g or not t:
                scores.append(0.0)
                continue
            try:
                score = sentence_bleu([t.split()], g.split(), smoothing_function=smoothie)
                scores.append(score)
            except:
                scores.append(0.0)
        return sum(scores) / len(scores)




    def compute_rouge(self,generated, gt):
        
        if not generated or not gt:
            return 0.0
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = []
        for g, t in zip(generated, gt):
            if not g or not t:
                scores.append(0.0)
                continue
            score = scorer.score(t, g)
            scores.append(score["rougeL"].fmeasure)
        return sum(scores) / len(scores)



    def compute_bertscore(self, generated, gt):

        if not generated or not gt:
            return 0.0
        # 过滤空字符串，防止 bert-score 报错
        pairs = [(g, t) for g, t in zip(generated, gt) if g and t]
        if not pairs:
            return 0.0
        
        g_list, t_list = zip(*pairs)
        try:
            P, R, F1 = bert_score(g_list, t_list, lang="en", rescale_with_baseline=True, verbose=False)
            return F1.mean().item()
        except Exception as e:
            logging.error(f"BERTScore calculation failed: {e}")
            return 0.0


    def compute_emotion_acc(self, pred, gt):

        if not pred or not gt:
            return 0.0

        try:
            return accuracy_score(gt, pred)
        except:
            return 0.0
        


    def compute_emotion_f1(self, pred, gt):

        if not pred or not gt:
            return 0.0

        try:
            return f1_score(gt, pred, average="macro")
        except:
            return 0.0
        


