import logging
import re

from bert_score import score as bert_score
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer
from minigpt4.common.registry import registry
from minigpt4.tasks.mosi_grpo import MOSIGRPOTask


@registry.register_task("sims_grpo")
class SIMSGRPOTask(MOSIGRPOTask):
    """GRPO for Chinese SIMS semantic imagination."""

    def _tokenize_for_similarity(self, text):
        return [
            char
            for char in re.sub(r"\s+", "", text)
            if char not in "，。！？；：、“”‘’（）()[]【】,.!?;:\"'"
        ]

    def _description_tokens(self, text):
        return self._tokenize_for_similarity(text)

    def _generation_length(self, text):
        return len(re.sub(r"\s+", "", text))

    def _extract_sentiment_score(self, text):
        match = re.search(r"\[Sentiment Score\]:\s*(-?\d+\.?\d*)", text)
        if match is None:
            return None
        try:
            value = float(match.group(1))
            return value if -1.0 <= value <= 1.0 else None
        except ValueError:
            return None

    def compute_bleu(self, generated, gt):
        smoothie = SmoothingFunction().method1
        scores = []
        for pred, ref in zip(generated, gt):
            pred_tokens = self._tokenize_for_similarity(pred)
            ref_tokens = self._tokenize_for_similarity(ref)
            if not pred_tokens or not ref_tokens:
                scores.append(0.0)
                continue
            scores.append(
                sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothie)
            )
        return sum(scores) / len(scores) if scores else 0.0

    def compute_rouge(self, generated, gt):
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        scores = []
        for pred, ref in zip(generated, gt):
            pred_text = " ".join(self._tokenize_for_similarity(pred))
            ref_text = " ".join(self._tokenize_for_similarity(ref))
            if not pred_text or not ref_text:
                scores.append(0.0)
                continue
            scores.append(scorer.score(ref_text, pred_text)["rougeL"].fmeasure)
        return sum(scores) / len(scores) if scores else 0.0

    def compute_bertscore(self, generated, gt):
        pairs = [(pred, ref) for pred, ref in zip(generated, gt) if pred and ref]
        if not pairs:
            return 0.0
        pred_list, ref_list = zip(*pairs)
        try:
            _, _, f1 = bert_score(
                list(pred_list),
                list(ref_list),
                lang="zh",
                rescale_with_baseline=True,
                verbose=False,
            )
            return f1.mean().item()
        except Exception as exc:
            logging.error("Chinese BERTScore calculation failed: %s", exc)
            return 0.0
