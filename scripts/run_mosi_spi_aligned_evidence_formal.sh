#!/usr/bin/env bash
set -Eeuo pipefail

# 正式训练只覆盖当前已验证无歧义的 m2（缺音频）与 m3（缺视觉）。
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-2}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_spi_aligned_evidence_formal.yaml}"
RUN_ROOT="${RUN_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-spi-aligned-evidence-formal}"
MODE_ORDER="${MODE_ORDER:-2 3}"
SEED="${SEED:-42}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$RUN_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

for mode in $MODE_ORDER; do
  if [[ "$mode" != "2" && "$mode" != "3" ]]; then
    echo "[ERROR] aligned evidence formal training only supports mode2/mode3" >&2
    exit 2
  fi
  output_dir="$RUN_ROOT/mode${mode}"
  done_file="$output_dir/.training_complete"
  mkdir -p "$output_dir"
  if [[ -f "$done_file" ]]; then
    echo "[SKIP] mode${mode} 已完成：$done_file"
    continue
  fi
  echo "===== MOSI aligned observed-evidence formal: mode${mode} ====="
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
  # 仅在训练命令正常退出后写完成标记，便于安全续跑。
  touch "$done_file"
done

echo "MOSI aligned observed-evidence m2/m3 formal training completed."
