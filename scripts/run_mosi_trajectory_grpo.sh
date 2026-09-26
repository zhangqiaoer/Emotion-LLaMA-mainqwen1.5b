#!/usr/bin/env bash
set -Eeuo pipefail

# 独立入口：不修改正在运行的旧实验，显式指定 Stage1 权重和实验输出目录。
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-2}"
MODE="${MODE:-3}"
ROUTE="${ROUTE:-trajectory}"
REFLECTION_WEIGHT="${REFLECTION_WEIGHT:-0.0}"
STAGE1_CKPT="${STAGE1_CKPT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosi-qwen1.5b-spi-temporal-mean-formal/mode3/20260918145743/checkpoint_best.pth}"
RUN_TAG="${RUN_TAG:-${ROUTE}-reflection${REFLECTION_WEIGHT}-m${MODE}}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/mosi-trajectory-grpo/${RUN_TAG}}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export UNSLOTH_RETURN_LOGITS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
cd "$PROJECT_ROOT"
test -f "$STAGE1_CKPT" || { echo "缺少 Stage1 权重：$STAGE1_CKPT" >&2; exit 1; }
exec "$PYTHON_BIN" train_mosi_trajectory.py \
  --mode "$MODE" --route "$ROUTE" --reflection-weight "$REFLECTION_WEIGHT" \
  --stage1-checkpoint "$STAGE1_CKPT" --output-dir "$OUTPUT_DIR" "$@"
