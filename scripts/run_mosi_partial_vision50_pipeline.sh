#!/usr/bin/env bash
set -Eeuo pipefail

# m3 目标上的 50% 视觉时序缺失完整队列：Stage1 成功后自动进入 Stage2。
# 该实验属于 partial-observation，不等同于标准 m3（视觉 100% 缺失）。
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-1}"
SEED="${SEED:-42}"
S1_CFG="$PROJECT_ROOT/train_configs/qwenmosi_spi_temporal_partial_vision50_formal.yaml"
S2_CFG="$PROJECT_ROOT/train_configs/qwenmosi_tgrf_head_partial_vision50.yaml"
S1_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-spi-m3-partial-vision50"
S2_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-tgrf-head-m3-partial-vision50"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }
latest_best() {
  find "$1" -type f -name checkpoint_best.pth -printf '%T@ %p\n' \
    | sort -nr | head -n 1 | cut -d' ' -f2-
}

mkdir -p "$S1_ROOT" "$S2_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[$(date '+%F %T')] Stage1 partial-vision50 start"
cd "$PROJECT_ROOT"
CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
  "$PYTHON_BIN" train.py --cfg-path "$S1_CFG" --options \
  run.seed="$SEED" run.output_dir="$S1_ROOT" \
  2>&1 | tee "$S1_ROOT/train.log"
touch "$S1_ROOT/STAGE1_COMPLETED"

S1_CKPT="$(latest_best "$S1_ROOT")"
[[ -n "$S1_CKPT" && -f "$S1_CKPT" ]] || fail "Stage1 未产生 checkpoint_best.pth"
echo "[$(date '+%F %T')] Stage2 start from $S1_CKPT"

CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
  "$PYTHON_BIN" train.py --cfg-path "$S2_CFG" --options \
  run.resume_ckpt_path="$S1_CKPT" \
  run.resume_reset_epoch=true \
  run.seed="$SEED" \
  run.output_dir="$S2_ROOT" \
  2>&1 | tee "$S2_ROOT/train.log"
touch "$S2_ROOT/STAGE2_COMPLETED"
echo "[$(date '+%F %T')] partial-vision50 pipeline completed"
