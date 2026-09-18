#!/usr/bin/env bash
set -Eeuo pipefail

# 从新版 SPI-SFT validation-best 初始化，用回归头效用奖励优化纯描述策略。
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-2}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_tgrf_head.yaml}"
SFT_ROOT="${SFT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-spi-temporal-mean-formal}"
RUN_ROOT="${RUN_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-tgrf-head}"
MODE_ORDER="${MODE_ORDER:-0 3 6}"
SEED="${SEED:-42}"
MAX_EPOCH="${MAX_EPOCH:-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
ITERS_PER_EPOCH="${ITERS_PER_EPOCH:-1284}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

select_sft_checkpoint() {
  find "$1" -mindepth 2 -maxdepth 2 -type f -name checkpoint_best.pth \
    -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-
}

[[ -f "$CFG_PATH" ]] || fail "缺少 TGRF-Head 配置：$CFG_PATH"
mkdir -p "$RUN_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

for mode in $MODE_ORDER; do
  output_dir="$RUN_ROOT/mode${mode}"
  completion_marker="$output_dir/run_completed.ok"
  if [[ "$SKIP_EXISTING" == "1" && -f "$completion_marker" ]]; then
    echo "[SKIP] 已完成 TGRF-Head：mode=${mode}"
    continue
  fi

  sft_checkpoint="$(select_sft_checkpoint "$SFT_ROOT/mode${mode}")"
  [[ -n "$sft_checkpoint" && -f "$sft_checkpoint" ]] \
    || fail "找不到新版 SPI-SFT checkpoint：$SFT_ROOT/mode${mode}"

  mkdir -p "$output_dir"
  echo "===== MOSI TGRF-Head mode=${mode} ====="
  echo "SFT checkpoint: $sft_checkpoint"
  echo "GPU / B / K:   $GPU_ID / $BATCH_SIZE / 4"
  echo "Output:         $output_dir"
  if [[ "$DRY_RUN" == "1" ]]; then
    continue
  fi

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
      "$PYTHON_BIN" train.py \
      --cfg-path "$CFG_PATH" \
      --options \
      datasets.mosi_imagination.batch_size="$BATCH_SIZE" \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      run.resume_ckpt_path="$sft_checkpoint" \
      run.resume_reset_epoch=true \
      run.max_epoch="$MAX_EPOCH" \
      run.iters_per_epoch="$ITERS_PER_EPOCH" \
      run.seed="$SEED" \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$RUN_ROOT/mode${mode}.log"

  touch "$completion_marker"
done

echo "MOSI TGRF-Head 队列完成。"
