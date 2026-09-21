#!/usr/bin/env bash
set -Eeuo pipefail

# m3 Prompt 单变量实验：每次只改变 token 位置、可见描述或完整模板。
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-0}"
VARIANT="${VARIANT:-legacy_append}"
SEED="${SEED:-42}"
DRY_RUN="${DRY_RUN:-0}"

case "$VARIANT" in
  legacy_append|placeholder_only|placeholder_with_description)
    CFG_PATH="$PROJECT_ROOT/train_configs/qwenmosi_spi_prompt_ablation_m3.yaml"
    EXTRA_OPTIONS=(
      datasets.mosi_imagination.build_info.prompt_ablation_variant="$VARIANT"
    )
    ;;
  full_aligned)
    CFG_PATH="$PROJECT_ROOT/train_configs/qwenmosi_spi_aligned_evidence_formal.yaml"
    EXTRA_OPTIONS=()
    ;;
  *)
    echo "[ERROR] unknown VARIANT=$VARIANT" >&2
    exit 2
    ;;
esac

RUN_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-spi-prompt-ablation-m3/$VARIANT"
mkdir -p "$RUN_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
echo "===== MOSI m3 Prompt ablation: $VARIANT ====="
echo "GPU: $GPU_ID"
echo "Config: $CFG_PATH"
echo "Output: $RUN_ROOT"
if [[ "$DRY_RUN" == "1" ]]; then
  exit 0
fi

cd "$PROJECT_ROOT"
CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
  "$PYTHON_BIN" train.py \
  --cfg-path "$CFG_PATH" \
  --options \
  datasets.mosi_imagination.build_info.missing_mode=3 \
  run.seed="$SEED" \
  run.output_dir="$RUN_ROOT" \
  "${EXTRA_OPTIONS[@]}"
touch "$RUN_ROOT/.training_complete"
