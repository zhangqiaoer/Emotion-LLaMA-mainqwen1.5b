#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI SPI-SFT 多随机种子训练入口。
# 每个 seed 使用独立根目录，绝不覆盖 seed42 的正式历史 checkpoint；
# 冒烟实验可把 MAX_EPOCH 设为 1，正式复现仍使用原协议的 20 epochs。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-0}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi.yaml}"
RUN_ROOT="${RUN_ROOT:?必须指定独立的 SFT RUN_ROOT}"
MODE_ORDER="${MODE_ORDER:-6}"
SEED="${SEED:?必须指定 SEED}"
MAX_EPOCH="${MAX_EPOCH:-20}"
ITERS_PER_EPOCH="${ITERS_PER_EPOCH:-550}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

[[ -f "$CFG_PATH" ]] || fail "缺少 SFT 配置：$CFG_PATH"
mkdir -p "$RUN_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

for mode in $MODE_ORDER; do
  output_dir="$RUN_ROOT/mode${mode}"
  log_file="$RUN_ROOT/mode${mode}.log"
  if [[ "$SKIP_EXISTING" == "1" ]] \
    && find "$output_dir" -type f -name checkpoint_best.pth -print -quit 2>/dev/null | grep -q .; then
    echo "[SKIP] 已存在 SPI-SFT checkpoint：seed=${SEED} mode=${mode}"
    continue
  fi

  mkdir -p "$output_dir"
  echo "===== MOSI SPI-SFT seed=${SEED} mode=${mode} ====="
  echo "Epochs: $MAX_EPOCH"
  echo "Output: $output_dir"
  if [[ "$DRY_RUN" == "1" ]]; then
    continue
  fi

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
      "$PYTHON_BIN" train.py \
      --cfg-path "$CFG_PATH" \
      --options \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      run.max_epoch="$MAX_EPOCH" \
      run.iters_per_epoch="$ITERS_PER_EPOCH" \
      run.seed="$SEED" \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$log_file"
done

echo "MOSI SPI-SFT seed=${SEED} 队列完成。"
