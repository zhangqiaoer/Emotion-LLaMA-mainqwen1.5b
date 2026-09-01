#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI Oracle semantic perspective 上界实验。
# Oracle 映射仅从真实缺失模态的人工语义描述构造，不读取 sentiment label；
# 随后使用与 TGRF description-only probe 完全相同的冻结主干和小型回归探针。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-0}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
SEED="${SEED:-42}"
PHASE="${PHASE:-all}"
MAX_EPOCH="${MAX_EPOCH:-12}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"
TRAIN_JSON="${TRAIN_JSON:-/home/zy/mywork/cmumosi-process/train/train.json}"
VALID_JSON="${VALID_JSON:-/home/zy/mywork/cmumosi-process/valid/valid.json}"
MAPPING_ROOT="${MAPPING_ROOT:-$CKPT_ROOT/mosi_oracle_description_maps}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-oracle-description-probe-seed${SEED}-fixed}"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

case "$PHASE" in
  prepare|train|all) ;;
  *) fail "PHASE 必须是 prepare、train 或 all，当前值：$PHASE" ;;
esac
for path in "$TRAIN_JSON" "$VALID_JSON" "$PROJECT_ROOT/scripts/run_mosi_dual_checkpoint_residual.sh"; do
  [[ -e "$path" ]] || fail "缺少 Oracle 前置资产：$path"
done
mkdir -p "$MAPPING_ROOT" "$OUTPUT_ROOT"

build_mapping() {
  local mode="$1"
  local mapping_path="$MAPPING_ROOT/mode${mode}_train_valid.json"
  if [[ "$SKIP_EXISTING" == "1" && -f "$mapping_path" ]]; then
    echo "[SKIP] 已存在 Oracle 映射：$mapping_path"
    return
  fi
  "$PYTHON_BIN" - "$TRAIN_JSON" "$VALID_JSON" "$mapping_path" "$mode" <<'PY'
import json
import os
import sys

train_path, valid_path, output_path, mode_text = sys.argv[1:]
mode = int(mode_text)
targets = {
    0: ("text", "audio", "vision"),
    1: ("text",),
    2: ("audio",),
    3: ("vision",),
    4: ("text", "audio"),
    5: ("text", "vision"),
    6: ("audio", "vision"),
}[mode]
mapping = {}
split_counts = {}
for split, path in (("train", train_path), ("valid", valid_path)):
    with open(path, "r", encoding="utf-8") as handle:
        samples = json.load(handle)
    split_counts[split] = len(samples)
    for sample in samples:
        sample_id = str(sample["id"])
        if sample_id in mapping:
            raise ValueError(f"Oracle sample_id 重复：{sample_id}")
        lines = []
        if "text" in targets:
            lines.append(f"[Utterance]: {sample['utterance']}")
        if "audio" in targets:
            lines.append(f"[Audio Description]: {sample['audio_description']}")
        if "vision" in targets:
            lines.append(f"[Visual Description]: {sample['video_description']}")
        # 严禁写入 sample['label']；Oracle 只表示真实缺失模态的语义上界。
        mapping[sample_id] = {"description": "\n".join(lines), "split": split}

payload = {
    "metadata": {
        "missing_mode": mode,
        "source": "ground-truth missing-modality semantic descriptions without sentiment labels",
        "split_counts": split_counts,
        "contains_test": False,
        "contains_sentiment_label": False,
    },
    "mapping": mapping,
}
os.makedirs(os.path.dirname(output_path), exist_ok=True)
temporary = f"{output_path}.tmp.{os.getpid()}"
with open(temporary, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, ensure_ascii=False, indent=2)
os.replace(temporary, output_path)
print(json.dumps(payload["metadata"], ensure_ascii=False))
PY
}

if [[ "$PHASE" == "prepare" || "$PHASE" == "all" ]]; then
  for mode in $MODE_ORDER; do
    build_mapping "$mode"
  done
fi

if [[ "$PHASE" == "train" || "$PHASE" == "all" ]]; then
  for mode in $MODE_ORDER; do
    [[ -f "$MAPPING_ROOT/mode${mode}_train_valid.json" ]] \
      || fail "训练前缺少 Oracle 映射：mode${mode}"
  done
  PROJECT_ROOT="$PROJECT_ROOT" CKPT_ROOT="$CKPT_ROOT" \
  GPU_ID="$GPU_ID" MODE_ORDER="$MODE_ORDER" PHASE=train \
  MAPPING_ROOT="$MAPPING_ROOT" PROBE_ROOT="$OUTPUT_ROOT" OUTPUT_ROOT="$OUTPUT_ROOT" \
  DESCRIPTION_SOURCE="Oracle missing-modality semantic perspective without sentiment labels" \
  DIRECT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-direct" \
  MODEL_STAGE=imagination_probe SEPARATE_IMAGINATION=true \
  MAX_EPOCH="$MAX_EPOCH" INIT_LR=5e-5 SEED="$SEED" \
  SKIP_EXISTING="$SKIP_EXISTING" DRY_RUN="$DRY_RUN" \
  bash "$PROJECT_ROOT/scripts/run_mosi_dual_checkpoint_residual.sh"
fi

echo "Oracle description probe 完成：PHASE=${PHASE} seed=${SEED} modes=${MODE_ORDER}"
