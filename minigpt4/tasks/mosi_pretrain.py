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
import numpy as np


from sklearn.metrics import accuracy_score, f1_score


def _get_batch_value(values, index, default=None):
    """把 batch 中的元数据安全转换为可写入 JSON 的 Python 标量。"""
    if values is None:
        return default
    try:
        value = values[index]
    except (IndexError, KeyError, TypeError):
        return default

    if torch.is_tensor(value):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


@registry.register_task("mosi_pretrain")
class MOSIPretrainTask(BaseTask):
    """
    针对 CMU-MOSI 数据集的预训练/微调任务
    - 支持文本生成的生成损失 (gen_loss)
    - 评估阶段支持 MOSI 标准指标 (MAE, Corr, Acc-2, Acc-7)
    """

    @classmethod
    def setup_task(cls, cfg):
        task = cls()
        task.val_max_new_tokens = int(cfg.run_cfg.get("val_max_new_tokens", 256))
        # 默认保持论文主评测的确定性解码；只有多候选可靠性实验显式开启采样。
        task.val_do_sample = bool(cfg.run_cfg.get("val_do_sample", False))
        task.val_top_p = float(cfg.run_cfg.get("val_top_p", 0.95))
        task.val_temperature = float(cfg.run_cfg.get("val_temperature", 0.9))
        task.val_repetition_penalty = float(
            cfg.run_cfg.get("val_repetition_penalty", 1.15)
        )
        # 模型加载过程可能重置全局 RNG；记录评估 seed，并在每个生成 batch 前显式恢复。
        task.val_sampling_seed = int(cfg.run_cfg.get("seed", 42))
        task._val_sampling_step = 0
        return task

    def train_step(self, model, samples):
        outputs = model(samples)
        # 返回完整输出，训练循环可分别记录主任务、反事实和匹配监督的量级。
        return outputs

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

        logging.info(f"Start MOSI training epoch {epoch}")
        header = f"MOSI Train Epoch [{epoch}]"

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
                outputs = self.train_step(model, samples)
                # MOSI-SFT/MTL 返回包含各分项损失的字典，而 TGRF、Standard-GRPO
                # 等奖励优化分支历史上直接返回标量 loss。这里同时兼容两种协议，
                # 避免父类训练循环升级为分项日志后破坏既有 GRPO 子类。
                if isinstance(outputs, dict):
                    loss = outputs["loss"]
                    loss_components = outputs
                else:
                    loss = outputs
                    loss_components = {}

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
            for loss_name in (
                "sentiment_loss",
                "description_loss",
                "consistency_loss",
                "counterfactual_loss",
                "alignment_loss",
                "rl_loss",
                "sft_anchor_loss",
                "reward_total",
                "reward_sentiment",
                "reward_semantic",
                "reward_length",
                "reward_std",
            ):
                component = loss_components.get(loss_name)
                if component is not None:
                    # reduction=none 时也统一记录 batch 均值，便于比较各损失量级。
                    metric_logger.update(
                        **{loss_name: float(component.detach().mean().item())}
                    )
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        metric_logger.synchronize_between_processes()
        logging.info("Averaged stats: " + str(metric_logger.global_avg()))

        return {
            k: "{:.6f}".format(meter.global_avg)
            for k, meter in metric_logger.meters.items()
        }


    def valid_step(self, model, samples):
                # 1. 前向传播计算验证集 Loss
                outputs = model(samples)
                loss_val = float(outputs["loss"].detach().item())
                emos_pred_head = outputs["emos_pred"].detach().cpu().numpy()  # 回归头预测（仅对比用）

                # 2. 生成文本推理结果
                if getattr(self, "val_do_sample", False):
                    # Unsloth/Transformers 在模型加载阶段可能把不同进程重置到同一 RNG 状态。
                    # 使用 run.seed + batch 序号在 generate 前重置 CPU/CUDA RNG，保证候选既可复现又能随 seed 改变。
                    sampling_seed = int(getattr(self, "val_sampling_seed", 42)) + int(
                        getattr(self, "_val_sampling_step", 0)
                    )
                    torch.manual_seed(sampling_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(sampling_seed)
                    if self._val_sampling_step == 0:
                        logging.info(
                            "Validation stochastic decoding explicitly reseeded: seed=%d",
                            sampling_seed,
                        )
                    self._val_sampling_step += 1
                generated = model.generate_from_samples(
                    samples,
                    max_new_tokens=getattr(self, "val_max_new_tokens", 256),
                    num_beams=1,
                    repetition_penalty=getattr(
                        self, "val_repetition_penalty", 1.15
                    ),
                    do_sample=getattr(self, "val_do_sample", False),
                    top_p=getattr(self, "val_top_p", 0.95),
                    temperature=getattr(self, "val_temperature", 0.9),
                )

                # SPI-SFT 与 gated V2 都必须使用模型自己生成的描述做第二次
                # 前向；验证主指标不得读取 teacher-forcing 的 GT 描述表示。
                use_spi_sentiment = bool(
                    getattr(model, "use_spi_sft_head", False)
                )
                use_gated_sentiment = bool(
                    getattr(model, "use_gated_sentiment_head", False)
                )
                spi_predictions = None
                gated_predictions = None
                if use_spi_sentiment:
                    spi_predictions = model.predict_spi_sentiment(
                        samples, generated
                    )
                elif use_gated_sentiment:
                    gated_predictions = model.predict_gated_sentiment(
                        samples, generated
                    )

                results = []
                reference_answers = samples.get(
                    "gt_description_answer", samples["answer"]
                )
                for i in range(len(generated)):
                    gen_text = generated[i]
                    if use_spi_sentiment:
                        gen_text = spi_predictions["generated_descriptions"][i]
                    elif use_gated_sentiment:
                        # external 模式下 Direct 自己生成的文本不会参与融合；
                        # 指标与样本文件必须记录真正送入 gate 的 TGRF 描述。
                        gen_text = gated_predictions["generated_descriptions"][i]
                    
                    # --- 核心：从生成文本中解析 [Sentiment Score] ---
                    pred_score = 0.0  # 默认值（解析失败时用）
                    parse_success = False
                    if use_spi_sentiment:
                        pred_score = float(
                            spi_predictions["final_pred"][i].detach().cpu().item()
                        )
                        parse_success = math.isfinite(pred_score)
                    elif use_gated_sentiment:
                        pred_score = float(
                            gated_predictions["final_pred"][i].detach().cpu().item()
                        )
                        parse_success = math.isfinite(pred_score)
                    else:
                        match = re.search(
                            r"\[Sentiment Score\]:\s*(-?\d+\.?\d*)", gen_text
                        )
                        if match:
                            try:
                                pred_score = float(match.group(1))
                                parse_success = True
                            except ValueError:
                                pred_score = 0.0

                    # 获取真实标签
                    gt_score = samples["sentiment"][i].item()
                    if use_spi_sentiment or use_gated_sentiment:
                        # 主指标来自生成描述的第二次前向，不记录含 GT 描述的 head。
                        head_pred = pred_score
                    else:
                        head_pred = float(emos_pred_head[i].item()) if hasattr(emos_pred_head[i], 'item') else float(emos_pred_head[i])

                    # 样本标识和缺失模式用于对齐 Direct 与 SPI 的逐样本预测。
                    # 这些字段只影响评测结果导出，不参与 loss 或模型前向计算。
                    sample_id = _get_batch_value(samples.get("sample_id"), i)
                    missing_mode = _get_batch_value(samples.get("missing_mode"), i)

                    result = {
                        "sample_id": sample_id,
                        "missing_mode": missing_mode,
                        "loss": loss_val,
                        "generated": gen_text,
                        "gt_text": reference_answers[i],
                        "sent_pred": pred_score,           # 从文本解析的分数（主指标）
                        "sent_head_pred": head_pred,        # 回归头分数（仅对比）
                        "sent_gt": gt_score,
                        "parse_success": parse_success
                    }
                    if use_spi_sentiment:
                        result["prediction_source"] = "spi_generated_description_head"
                    if use_gated_sentiment:
                        result.update(
                            {
                                "direct_sent_pred": float(
                                    gated_predictions["direct_pred"][i]
                                    .detach()
                                    .cpu()
                                    .item()
                                ),
                                "gated_residual": float(
                                    gated_predictions["residual"][i]
                                    .detach()
                                    .cpu()
                                    .item()
                                ),
                                "gated_weight": float(
                                    gated_predictions["gate"][i]
                                    .detach()
                                    .cpu()
                                    .item()
                                ),
                                # 明确记录内容归因条件，避免三组结果在整理时混淆。
                                "imagination_control": gated_predictions[
                                    "imagination_control"
                                ],
                            }
                        )
                        if "oracle_shuffled_pred" in outputs:
                            # oracle 字段只用于诊断，不替换 generated-description 主指标。
                            result.update(
                                {
                                    "oracle_normal_sent_pred": float(
                                        emos_pred_head[i].item()
                                    ),
                                    "oracle_shuffle_sent_pred": float(
                                        outputs["oracle_shuffled_pred"][i]
                                        .detach()
                                        .cpu()
                                        .item()
                                    ),
                                    "oracle_normal_gate": float(
                                        outputs["oracle_normal_gate"][i]
                                        .detach()
                                        .cpu()
                                        .item()
                                    ),
                                    "oracle_shuffle_gate": float(
                                        outputs["oracle_shuffled_gate"][i]
                                        .detach()
                                        .cpu()
                                        .item()
                                    ),
                                }
                            )
                    results.append(result)
                    
                return results

    

    def after_evaluation(self, val_result, split_name, epoch):
            if not val_result:
                return {"agg_metrics": 0.0}

            # 整理预测值和真实值
            losses = [item["loss"] for item in val_result]
            generated = [item["generated"] for item in val_result]
            gt = [item["gt_text"] for item in val_result]
            
            # 确保是 float32 类型的 numpy 数组
            y_pred = np.array([item["sent_pred"] for item in val_result], dtype=np.float32)
            y_true = np.array([item["sent_gt"] for item in val_result], dtype=np.float32)

            # 1. 计算文本生成指标
            mean_loss = sum(losses) / len(losses)
            bleu = self.compute_bleu(generated, gt)
            rouge = self.compute_rouge(generated, gt)
            bertscore = self.compute_bertscore(generated, gt)
            
            # 2. 计算 MOSI 标准回归/分类指标
            # 计算 MAE
            mae = np.mean(np.abs(y_pred - y_true))

            # 计算相关系数 Corr (增加对 NaN 的处理)
            try:
                corr = np.corrcoef(y_pred, y_true)[0][1]
                if np.isnan(corr): corr = 0.0
            except:
                corr = 0.0


        
        #基于区间 [a_min, a_max] 将预测值和真实值分成几个类别，然后计算准确率。这里分别计算了三个区间（[-3, 3]、[-2, 2] 和 [-1, 1]）的准确率。
        
            y_preds_a3 = np.clip(y_pred, -1.0, 1.0)
            y_true_a3 = np.clip(y_true, -1.0, 1.0)
            mult_a3 = self.__multiclass_acc(y_preds_a3, y_true_a3)


            y_preds_a5 = np.clip(y_pred, -2.0, 2.0)
            y_true_a5 = np.clip(y_true, -2.0, 2.0)
            mult_a5 = self.__multiclass_acc(y_preds_a5, y_true_a5)
        

            # Acc-7 (按论文惯例，clip 到 [-3, 3] 后四舍五入匹配)
            y_pred_a7 = np.clip(y_pred, -3.0, 3.0)
            y_true_a7 = np.clip(y_true, -3.0, 3.0)
            mult_a7 = self.__multiclass_acc(y_pred_a7, y_true_a7)

            # Acc-2 Non-0 (不包含 0 的二分类)
            non_zeros = np.array([i for i, e in enumerate(y_true) if e != 0])
            if len(non_zeros) > 0:
                nz_truth = (y_true[non_zeros] > 0)
                nz_preds = (y_pred[non_zeros] > 0)
                non_zeros_acc2 = accuracy_score(nz_truth, nz_preds)
                non_zeros_f1 = f1_score(nz_truth, nz_preds, average='weighted')
            else:
                non_zeros_acc2, non_zeros_f1 = 0.0, 0.0

            # Acc-2 Has-0 (包含 0 的二分类)
            binary_truth = (y_true >= 0)
            binary_preds = (y_pred >= 0)
            has0_acc2 = accuracy_score(binary_truth, binary_preds)
            has0_f1 = f1_score(binary_truth, binary_preds, average='weighted')

            # 3. 组装结果
            eval_results = {
                "val_loss": round(float(mean_loss), 4),
                "MAE": round(float(mae), 4),
                "Corr": round(float(corr), 4),
                "Non0_Acc2": round(float(non_zeros_acc2), 4),
                "Non0_F1": round(float(non_zeros_f1), 4),
                "Has0_Acc2": round(float(has0_acc2), 4),
                "Has0_F1": round(float(has0_f1), 4),
                "Mult_acc_5": round(float(mult_a5), 4),
                "Mult_Acc7": round(float(mult_a7), 4),
                "BLEU": round(float(bleu), 4),
                "ROUGE": round(float(rouge), 4),
                "BERTScore": round(float(bertscore), 4),
                # 日志展示指标可保留四位小数，但模型选择必须使用完整精度；
                # 否则相邻 epoch 会因同为 0.8515 被错误判定为没有提升。
                "agg_metrics": float(corr)
            }

            logging.info(f"[{split_name}] Epoch {epoch} Results: {eval_results}")
            
            return eval_results
   

    # --- 以下保留你原有的生成指标计算函数 ---
    def compute_bleu(self, generated, gt):
        if not generated or not gt: return 0.0
        smoothie = SmoothingFunction().method1
        scores = [sentence_bleu([t.split()], g.split(), smoothing_function=smoothie) 
                  for g, t in zip(generated, gt) if g and t]
        return sum(scores) / len(scores) if scores else 0.0

    # (Rouge 和 BERTScore 函数可以根据需要保留，逻辑一致)

   
    def __multiclass_acc(self, preds, truths):
        """
        MOSI 标准多分类准确率计算：将连续值四舍五入到最近的整数进行匹配
        """
        return np.sum(np.round(preds) == np.round(truths)) / float(len(truths))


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
        





 
