#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI TemporalResampler + Description Mean Pooling 正式训练入口。
# 支持 MODE_ORDER 顺序排队；每个模式完成后写入标记，避免误把中途 checkpoint 当成完整实验。
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-2}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_spi_temporal_mean_formal.yaml}"
RUN_ROOT="${RUN_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-spi-temporal-mean-formal}"
MODE_ORDER="${MODE_ORDER:-0 3 6}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$RUN_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

for mode in $MODE_ORDER; do
  output_dir="$RUN_ROOT/mode${mode}"
  completion_marker="$output_dir/run_completed.ok"

  if [[ "$SKIP_EXISTING" == "1" && -f "$completion_marker" ]]; then
    echo "[SKIP] Completed formal run: mode${mode}"
    continue
  fi

  mkdir -p "$output_dir"
  echo "===== MOSI Temporal+Mean formal training: mode${mode} ====="
  echo "GPU: $GPU_ID"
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
      run.seed="$SEED" \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$RUN_ROOT/mode${mode}.log"

  # 只有 train.py 正常退出才写完成标记，失败后重跑不会被错误跳过。
  touch "$completion_marker"
done

echo "MOSI Temporal+Mean formal runs completed."
