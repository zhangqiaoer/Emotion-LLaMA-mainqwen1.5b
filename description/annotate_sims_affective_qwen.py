#!/usr/bin/env python3
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


SYSTEM_PROMPT = """你是一个中文多模态情感语义标注助手。

你的任务是基于台词、低层音频描述、低层视觉描述和已有情感标签，补充更高层的情感语义描述。

要求：
1. 不要只重复音高、语速、音量、眉头下压、嘴部张开等低层特征。
2. 要解释这些线索可能表达的情绪状态，如不满、抗拒、轻松、调侃、紧张、压抑、兴奋、亲切、讽刺、委屈、无奈等。
3. 不要编造具体剧情，只基于给定信息。
4. 可以参考 sentiment_score 和 annotation，但不要写“因为标签是正向/负向”。
5. 输出必须是严格 JSON，不要 Markdown，不要额外解释。

输出字段：
{
  "audio_affective_description": "...",
  "video_affective_description": "...",
  "sentiment_evidence": "...",
  "ambiguity": "low/medium/high"
}
"""


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_done_ids(path):
    if not path.exists():
        return set()
    done = set()
    for row in iter_jsonl(path):
        done.add(row["id"])
    return done


def build_user_prompt(row):
    return f"""请为下面样本补充情感语义描述。

样本 ID: {row['id']}
台词 utterance:
{row['utterance']}

原始音频低层描述 audio_description:
{row['audio_description']}

原始视觉低层描述 video_description:
{row['video_description']}

sentiment_score: {row['sentiment_score']}
annotation: {row['annotation']}

请只输出严格 JSON。"""


def extract_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in response: {text[:200]}")
    return json.loads(text[start : end + 1])


def call_qwen(row, model, base_url, api_key, temperature, timeout):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(row)},
        ],
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return extract_json(content), data.get("usage", {})


def validate_annotation(ann):
    required = [
        "audio_affective_description",
        "video_affective_description",
        "sentiment_evidence",
        "ambiguity",
    ]
    for key in required:
        if key not in ann or not isinstance(ann[key], str) or not ann[key].strip():
            raise ValueError(f"Missing/empty field: {key}")
    if ann["ambiguity"] not in {"low", "medium", "high"}:
        raise ValueError(f"Invalid ambiguity: {ann['ambiguity']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/home/zy/mywork/SIMS/pilot/sims_affective_pilot_input.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/zy/mywork/SIMS/pilot/sims_affective_pilot_qwen3max.jsonl"),
    )
    parser.add_argument("--model", default=os.environ.get("ALIYUN_MODEL", "qwen3-max"))
    parser.add_argument("--base-url", default=os.environ.get("ALIYUN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    parser.add_argument("--api-key-env", default="ALIYUN_ACCESS_KEY_SECRET")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--limit", type=int, default=0, help="0 means all")
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {args.api_key_env}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = read_done_ids(args.output)
    rows = list(iter_jsonl(args.input))
    if args.limit > 0:
        rows = rows[: args.limit]

    count = 0
    with open(args.output, "a", encoding="utf-8") as out:
        for row in rows:
            if row["id"] in done:
                continue
            last_error = None
            for attempt in range(1, args.max_retries + 1):
                try:
                    ann, usage = call_qwen(
                        row=row,
                        model=args.model,
                        base_url=args.base_url,
                        api_key=api_key,
                        temperature=args.temperature,
                        timeout=args.timeout,
                    )
                    validate_annotation(ann)
                    merged = dict(row)
                    merged.update(ann)
                    merged["annotator_model"] = args.model
                    merged["usage"] = usage
                    out.write(json.dumps(merged, ensure_ascii=False) + "\n")
                    out.flush()
                    count += 1
                    print(f"[OK] {count}: {row['id']}")
                    break
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                    last_error = exc
                    wait = args.sleep * attempt + 1.0
                    print(f"[WARN] {row['id']} attempt {attempt} failed: {exc}; sleep {wait:.1f}s")
                    time.sleep(wait)
            else:
                failed = dict(row)
                failed["annotation_error"] = str(last_error)
                out.write(json.dumps(failed, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[FAIL] {row['id']}: {last_error}")
            time.sleep(args.sleep)

    print(f"Finished. Newly annotated: {count}. Output: {args.output}")


if __name__ == "__main__":
    main()
