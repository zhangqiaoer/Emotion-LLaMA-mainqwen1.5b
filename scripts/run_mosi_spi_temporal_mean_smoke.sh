#!/usr/bin/env bash
set -Eeuo pipefail

# 只验收 m0/m3/m6 的两轮训练；输出目录与旧 EOS/单 token 路线隔离。
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-2}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_spi_temporal_mean_smoke.yaml}"
RUN_ROOT="${RUN_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-spi-temporal-mean-smoke}"
MODE_ORDER="${MODE_ORDER:-0 3 6}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$RUN_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

for mode in $MODE_ORDER; do
  output_dir="$RUN_ROOT/mode${mode}"
  if [[ "$SKIP_EXISTING" == "1" ]] \
    && find "$output_dir" -type f -name checkpoint_last.pth -print -quit 2>/dev/null | grep -q .; then
    echo "[SKIP] Existing two-epoch smoke checkpoint: mode${mode}"
    continue
  fi

  mkdir -p "$output_dir"
  echo "===== MOSI Temporal+Mean smoke: mode${mode} ====="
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
done

echo "MOSI m0/m3/m6 Temporal+Mean smoke runs completed."
