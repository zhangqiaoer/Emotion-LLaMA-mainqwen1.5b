#!/usr/bin/env python3
"""Use an OpenAI-compatible endpoint to annotate MOSI textual semantic perspectives.

The annotator intentionally sends only ``id`` and ``utterance``. Dataset labels,
audio descriptions, and visual descriptions never enter the request payload.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import ssl
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# 标注是一个按 sample_id 断点续跑的连续任务；模型只是当前
# 请求的执行器，切换模型不会清空已通过校验的标注。
MODEL_DEFAULTS = ("qwen3.8-max", "glm-5.3", "qwen3.8-flash")
BASE_URL_DEFAULT = (
    "https://ws-6zkrm23fi09p1gmx.cn-beijing.maas.aliyuncs.com/"
    "compatible-mode/v1"
)
PROMPT_VERSION = "mosi_text_description_v2"
FORBIDDEN_NON_TEXTUAL = re.compile(
    r"\b(voice|vocal|pitch|volume|prosod(?:y|ic)|acoustic|facial|face|gesture|"
    r"smil(?:e|ing)|frown(?:ing)?|eyebrow|brow|lip|gaze|body language)\b",
    re.I,
)
FORBIDDEN_LABEL = re.compile(
    r"\b(sentiment score|ground[- ]?truth|class label|dataset label)\b|"
    r"(?:score|rating)\s*(?:of|=|:)\s*[-+]?\d+(?:\.\d+)?",
    re.I,
)

SYSTEM_PROMPT = """You are an annotator of text-specific affective semantics for multimodal sentiment analysis.

Given ONLY the transcript, write one concise description of the affective meaning contributed by the textual modality.

Focus on the linguistic cues that are useful for sentiment understanding, such as:
- evaluative stance or attitude,
- communicative intent,
- preference, comparison, approval, criticism, or dissatisfaction,
- affective direction and intensity when clearly supported by the wording,
- modifiers such as negation, intensification, hedging, or uncertainty.

Describe the meaning at a high semantic level rather than paraphrasing the original sentence.

Do not introduce information from vocal tone, facial expression, gestures, dataset labels, sentiment scores, or any other source outside the transcript. Do not infer emotions or intentions that are not supported by the words. If the textual evidence is weak, neutral, or ambiguous, preserve that uncertainty.

Return exactly one valid JSON object:
{"text_description":"..."}"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", default="/home/zy/mywork/cmumosi-process",
        help="Directory containing train/train.json, valid/valid.json and test/test.json",
    )
    parser.add_argument(
        "--output-dir",
        default=("/home/zy/mywork/cmumosi-process/text_semantic_annotations/"
                 "deepseek-v4.1-flash-v3-concise"),
    )
    parser.add_argument("--splits", nargs="+", choices=("train", "valid", "test"),
                        default=("train", "valid", "test"))
    parser.add_argument(
        "--models", nargs="+", default=list(MODEL_DEFAULTS),
        help="Model fallback order; quota exhaustion advances globally to the next model",
    )
    parser.add_argument(
        "--model", default="",
        help="Backward-compatible single-model override; when set, --models is ignored",
    )
    parser.add_argument("--base-url", default=os.getenv("DASHSCOPE_BASE_URL", BASE_URL_DEFAULT))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0,
                        help="Maximum new samples per split; 0 means all remaining samples")
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="API completion budget including hidden reasoning tokens")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.workers < 1 or args.limit < 0 or args.max_attempts < 1
            or args.max_tokens < 64):
        parser.error("workers/max-attempts must be positive and limit must be nonnegative")
    if not os.getenv("DASHSCOPE_API_KEY"):
        parser.error("Set DASHSCOPE_API_KEY in the shell; never store the key in this script")
    if args.model:
        args.models = [args.model]
    if not args.models or len(set(args.models)) != len(args.models):
        parser.error("models must be a non-empty list without duplicates")
    return args


def is_quota_error(exc):
    """只有额度／限流错误才永久切换模型，网络抖动仍重试当前模型。"""
    message = str(exc).lower()
    markers = (
        "http 429", "quota", "rate limit", "ratelimit", "too many requests",
        "insufficient balance", "insufficient_quota", "resource exhausted",
        "throttl", "额度", "限流", "余额不足",
    )
    return any(marker in message for marker in markers)


class ModelRouter:
    """线程安全的全局模型路由，额度用尽后所有 worker 共享切换结果。"""

    def __init__(self, models):
        self.models = tuple(models)
        self.index = 0
        self.exhausted = set()
        self.lock = threading.Lock()

    def current(self):
        with self.lock:
            if len(self.exhausted) == len(self.models):
                raise RuntimeError("All annotation models exhausted their quota")
            while self.models[self.index] in self.exhausted:
                self.index = (self.index + 1) % len(self.models)
            return self.models[self.index]

    def exhaust(self, model):
        with self.lock:
            self.exhausted.add(model)
            if len(self.exhausted) == len(self.models):
                raise RuntimeError("All annotation models exhausted their quota")
            while self.models[self.index] in self.exhausted:
                self.index = (self.index + 1) % len(self.models)
            replacement = self.models[self.index]
        print(f"[model-router] {model} quota unavailable; switch to {replacement}", flush=True)
        return replacement


def load_json_array(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError(f"{path} must contain a JSON array")
    seen = set()
    for row in payload:
        if not isinstance(row, dict) or not row.get("id") or not row.get("utterance"):
            raise ValueError(f"Invalid MOSI row in {path}")
        sample_id = str(row["id"])
        if sample_id in seen:
            raise ValueError(f"Duplicate id={sample_id} in {path}")
        seen.add(sample_id)
    return payload


def load_completed(path: Path):
    completed = {}
    if not path.exists():
        return completed
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row["sample_id"])
        if sample_id in completed:
            raise ValueError(f"Duplicate id={sample_id} at {path}:{line_no}")
        completed[sample_id] = row
    return completed


def extract_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError("Response does not contain a JSON object")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Response JSON must be an object")
    return value


def normalize_words(text: str):
    return re.findall(r"[a-z0-9']+", text.lower())


def validate_annotation(value, transcript):
    expected = {"text_description"}
    if set(value) != expected:
        raise ValueError(f"Expected exactly {sorted(expected)}, got {sorted(value)}")
    description = " ".join(str(value["text_description"]).split())
    if description.startswith("[") or not description:
        raise ValueError("text_description must contain the plain description without a field prefix")
    count = len(normalize_words(description))
    if not 6 <= count <= 45:
        raise ValueError(f"Description length {count} is outside the accepted 6-45 range")
    if FORBIDDEN_NON_TEXTUAL.search(description):
        raise ValueError("Description leaks audio/visual evidence")
    if FORBIDDEN_LABEL.search(description):
        raise ValueError("Description contains a label or numeric-score reference")
    # 长文本如果几乎逐字复制，则不是语义抽象；短句不做此强制约束。
    source, target = set(normalize_words(transcript)), set(normalize_words(description))
    if len(source) >= 8 and len(source & target) / max(1, len(source)) > 0.85:
        raise ValueError("Description copies too much of the transcript")
    return {"text_description": description}


def call_chat_completion(
    api_key, base_url, model, messages, temperature, timeout, max_tokens=512
):
    """使用标准库调用 OpenAI 兼容接口，避免污染现有训练环境。"""
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=payload,
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    # 部分 Conda 环境的 OpenSSL 默认 CA 路径会指向构建机目录。
    # 显式使用 certifi/系统 CA，仍保留完整 TLS 证书校验。
    try:
        import certifi
        ssl_context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ssl_context = ssl.create_default_context(cafile="/etc/ssl/certs/ca-certificates.crt")
    try:
        with urlopen(request, timeout=timeout, context=ssl_context) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Network error: {exc.reason}") from exc
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Malformed API response: {str(result)[:1000]}") from exc
    return content, result.get("usage") or {}


def request_one(args, sample, router):
    transcript = " ".join(str(sample["utterance"]).split())
    feedback = ""
    for attempt in range(1, args.max_attempts + 1):
        user = f"Transcript:\n{transcript}"
        if feedback:
            user += ("\n\nYour previous response failed validation. Correct it without adding "
                     f"explanations. Validation error: {feedback}")
        try:
            model = router.current()
            content, usage = call_chat_completion(
                os.environ["DASHSCOPE_API_KEY"], args.base_url, model,
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
                args.temperature, args.timeout, args.max_tokens,
            )
            annotation = validate_annotation(extract_json(content), transcript)
            return annotation, {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "attempts": attempt,
            }
        except Exception as exc:
            feedback = str(exc)[:300]
            if is_quota_error(exc):
                router.exhaust(model)
            if attempt == args.max_attempts:
                raise
            # 指数退避加少量随机抖动，避免并发请求同时重试。
            time.sleep(min(30.0, 2 ** (attempt - 1)) + random.random())


def annotate_split(args, split, router):
    source = Path(args.data_root) / split / f"{split}.json"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / f"{split}.jsonl"
    output_json = output_dir / f"{split}.json"
    failures_path = output_dir / f"{split}.failures.jsonl"
    samples = load_json_array(source)
    completed = load_completed(output_jsonl)
    pending = [row for row in samples if str(row["id"]) not in completed]
    if args.limit:
        pending = pending[:args.limit]
    print(f"[{split}] total={len(samples)} completed={len(completed)} pending_now={len(pending)}")
    lock = threading.Lock()

    def work(sample):
        annotation, _usage = request_one(args, sample, router)
        # sample_id 仅用于与原数据对齐；语义标注本身只保留 text_description。
        return {
            "sample_id": str(sample["id"]),
            "text_description": annotation["text_description"],
        }

    with output_jsonl.open("a", encoding="utf-8") as sink, \
            failures_path.open("a", encoding="utf-8") as failure_sink, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, sample): sample for sample in pending}
        for index, future in enumerate(as_completed(futures), 1):
            sample = futures[future]
            try:
                row = future.result()
                with lock:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                    sink.flush()
                    completed[row["sample_id"]] = row
            except Exception as exc:
                failure = {
                    "sample_id": str(sample["id"]),
                    "error": str(exc)[:1000],
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                with lock:
                    failure_sink.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    failure_sink.flush()
            if index % 25 == 0 or index == len(pending):
                print(f"[{split}] processed={index}/{len(pending)} passed_total={len(completed)}")

    # 合并文件按原数据顺序输出，方便后续稳定加载与审计。
    ordered = [completed[str(row["id"])] for row in samples if str(row["id"]) in completed]
    temporary = output_json.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(output_json)
    return len(ordered), len(samples)


def main():
    args = parse_args()
    random.seed(args.seed)
    router = ModelRouter(args.models)
    print("Model fallback order:", " -> ".join(args.models), flush=True)
    summary = {}
    for split in args.splits:
        summary[split] = annotate_split(args, split, router)
    print("Summary:", summary)


if __name__ == "__main__":
    main()
