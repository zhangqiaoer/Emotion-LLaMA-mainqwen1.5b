#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-2}"
DATASET="${DATASET:-mosi}"
SPLIT="${SPLIT:-valid}"
MODES="${MODES:-0 2 3 6}"
MODEL_PATH="${MODEL_PATH:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/Qwen2.5-1.5b-instruct}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-qwen-prompt-only-zero-shot}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
LIMIT="${LIMIT:-0}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"

echo "===== Qwen prompt-only zero-shot ====="
echo "GPU:          $GPU_ID"
echo "Dataset:      $DATASET"
echo "Split:        $SPLIT"
echo "Modes:        $MODES"
echo "Model:        $MODEL_PATH"
echo "Output root:  $OUTPUT_ROOT"
echo "Limit:        $LIMIT"
echo "Python:       $PYTHON_BIN"

CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
"$PYTHON_BIN" scripts/run_qwen_prompt_only_zero_shot.py \
  --dataset "$DATASET" \
  --split "$SPLIT" \
  --modes $MODES \
  --model-path "$MODEL_PATH" \
  --output-root "$OUTPUT_ROOT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --limit "$LIMIT"
