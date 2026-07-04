#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

try:
    from rouge_score import rouge_scorer
except Exception:
    rouge_scorer = None


TARGETS = {
    0: ("audio", "visual", "text"),
    1: ("text",),
    2: ("audio",),
    3: ("visual",),
    4: ("text", "audio"),
    5: ("text", "visual"),
    6: ("audio", "visual"),
}

PREFIXES = {
    "audio": "[Audio Description]:",
    "visual": "[Visual Description]:",
    "text": "[Utterance]:",
}


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_fields(text):
    fields = {}
    current = None
    buf = []

    def flush():
        nonlocal current, buf
        if current is not None:
            fields[current] = "\n".join(buf).strip()
        current = None
        buf = []

    for raw in text.splitlines():
        line = raw.strip()
        matched = False
        for key, prefix in PREFIXES.items():
            if line.startswith(prefix):
                flush()
                current = key
                buf = [line.split(":", 1)[1].strip()]
                matched = True
                break
        if matched:
            continue
        if line.startswith("[Sentiment Score]:"):
            flush()
            continue
        if current is not None:
            buf.append(line)
    flush()
    return fields


def bleu_score(preds, refs):
    smoothie = SmoothingFunction().method1
    vals = []
    for pred, ref in zip(preds, refs):
        if not pred or not ref:
            vals.append(0.0)
            continue
        vals.append(sentence_bleu([ref.split()], pred.split(), smoothing_function=smoothie))
    return sum(vals) / len(vals) if vals else 0.0


def rouge_l(preds, refs):
    if rouge_scorer is None:
        vals = []
        for pred, ref in zip(preds, refs):
            p_tokens = pred.split()
            r_tokens = ref.split()
            if not p_tokens or not r_tokens:
                vals.append(0.0)
                continue
            lcs = lcs_len(p_tokens, r_tokens)
            precision = lcs / len(p_tokens)
            recall = lcs / len(r_tokens)
            if precision + recall == 0:
                vals.append(0.0)
            else:
                vals.append(2 * precision * recall / (precision + recall))
        return sum(vals) / len(vals) if vals else 0.0

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    vals = []
    for pred, ref in zip(preds, refs):
        if not pred or not ref:
            vals.append(0.0)
            continue
        vals.append(scorer.score(ref, pred)["rougeL"].fmeasure)
    return sum(vals) / len(vals) if vals else 0.0


def lcs_len(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            if x == y:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def bert_score(preds, refs):
    pairs = [(p, r) for p, r in zip(preds, refs) if p and r]
    if not pairs:
        return 0.0
    try:
        from bert_score import score

        p_list, r_list = zip(*pairs)
        _, _, f1 = score(list(p_list), list(r_list), lang="en", rescale_with_baseline=True, verbose=False)
        return float(f1.mean().item())
    except Exception as exc:
        print(f"[warn] BERTScore failed: {exc}")
        return 0.0


def find_run_dir(mode_dir):
    mode_dir = Path(mode_dir)
    if (mode_dir / "result" / "best_epoch_results.jsonl").exists():
        return mode_dir
    candidates = [
        p for p in mode_dir.iterdir()
        if p.is_dir() and (p / "result" / "best_epoch_results.jsonl").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"No best_epoch_results.jsonl found under {mode_dir}")
    return sorted(candidates, key=lambda p: p.name)[-1]


def evaluate_file(path, mode, include_bertscore):
    rows = read_jsonl(path)
    targets = TARGETS[int(mode)]
    out = {}
    all_preds, all_refs = [], []

    for key in targets:
        preds, refs = [], []
        missing_pred = 0
        missing_ref = 0
        for row in rows:
            gen_fields = extract_fields(row["generated"])
            gt_fields = extract_fields(row["gt_text"])
            pred = gen_fields.get(key, "")
            ref = gt_fields.get(key, "")
            missing_pred += int(not bool(pred))
            missing_ref += int(not bool(ref))
            preds.append(pred)
            refs.append(ref)
        metrics = {
            "BLEU": bleu_score(preds, refs),
            "ROUGE_L": rouge_l(preds, refs),
            "missing_pred": missing_pred,
            "missing_ref": missing_ref,
            "n": len(rows),
        }
        if include_bertscore:
            metrics["BERTScore"] = bert_score(preds, refs)
        out[key] = metrics
        all_preds.extend(preds)
        all_refs.extend(refs)

    merged = {
        "BLEU": bleu_score(all_preds, all_refs),
        "ROUGE_L": rouge_l(all_preds, all_refs),
        "missing_pred": sum(v["missing_pred"] for v in out.values()),
        "missing_ref": sum(v["missing_ref"] for v in out.values()),
        "n": len(all_preds),
    }
    if include_bertscore:
        merged["BERTScore"] = bert_score(all_preds, all_refs)
    out["all"] = merged
    return out


def main():
    parser = argparse.ArgumentParser(description="Evaluate missing-description quality from MOSI best epoch results.")
    parser.add_argument("--sft-root", required=True)
    parser.add_argument("--grpo-root", required=True)
    parser.add_argument("--modes", default="2 3 6")
    parser.add_argument("--bertscore", action="store_true")
    args = parser.parse_args()

    rows = []
    for method, root in [("SFT", args.sft_root), ("GRPO", args.grpo_root)]:
        for mode in args.modes.split():
            run_dir = find_run_dir(Path(root) / f"mode{mode}")
            path = run_dir / "result" / "best_epoch_results.jsonl"
            metrics = evaluate_file(path, int(mode), args.bertscore)
            for field, values in metrics.items():
                rows.append((method, mode, field, values, str(path)))

    headers = ["Method", "Mode", "Field", "BLEU", "ROUGE_L"]
    if args.bertscore:
        headers.append("BERTScore")
    headers += ["MissingPred", "MissingRef", "N"]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for method, mode, field, values, _ in rows:
        cols = [
            method,
            f"mode{mode}",
            field,
            f"{values['BLEU']:.4f}",
            f"{values['ROUGE_L']:.4f}",
        ]
        if args.bertscore:
            cols.append(f"{values['BERTScore']:.4f}")
        cols += [str(values["missing_pred"]), str(values["missing_ref"]), str(values["n"])]
        print("| " + " | ".join(cols) + " |")


if __name__ == "__main__":
    main()
