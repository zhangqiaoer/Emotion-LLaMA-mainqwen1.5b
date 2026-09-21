#!/usr/bin/env bash
set -Eeuo pipefail

# m2/m3 三路线公平对照：保持旧 Prompt、TemporalResampler 与训练协议一致。
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_stage1_three_routes.yaml}"
GPU_ID="${GPU_ID:-2}"
ROUTE="${ROUTE:-fusion_regression}"
MODE="${MODE:-2}"
SEED="${SEED:-42}"
DRY_RUN="${DRY_RUN:-0}"

if [[ "$MODE" != "2" && "$MODE" != "3" ]]; then
  echo "[ERROR] MODE must be 2 or 3" >&2
  exit 2
fi

case "$ROUTE" in
  fusion_regression)
    TARGET_TYPE=description_only
    USE_SPI=true
    USE_FUSION=true
    ;;
  direct_score_generation)
    TARGET_TYPE=score_only
    USE_SPI=false
    USE_FUSION=false
    ;;
  description_score_generation)
    TARGET_TYPE=description_score
    USE_SPI=false
    USE_FUSION=false
    ;;
  *)
    echo "[ERROR] unknown ROUTE=$ROUTE" >&2
    exit 2
    ;;
esac

RUN_ROOT="$CKPT_ROOT/save_checkpoint-mosi-stage1-three-routes/$ROUTE/mode$MODE"
mkdir -p "$RUN_ROOT"
echo "Route: $ROUTE | Mode: m$MODE | GPU: $GPU_ID"
echo "Target: $TARGET_TYPE | SPI head: $USE_SPI | Observed fusion: $USE_FUSION"
echo "Output: $RUN_ROOT"
if [[ "$DRY_RUN" == "1" ]]; then
  exit 0
fi

cd "$PROJECT_ROOT"
CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
  "$PYTHON_BIN" train.py \
  --cfg-path "$CFG_PATH" \
  --options \
  datasets.mosi_imagination.build_info.missing_mode="$MODE" \
  datasets.mosi_imagination.build_info.generation_target_type="$TARGET_TYPE" \
  model.use_spi_sft_head="$USE_SPI" \
  model.spi_use_observed_fusion="$USE_FUSION" \
  run.seed="$SEED" \
  run.output_dir="$RUN_ROOT"
touch "$RUN_ROOT/.training_complete"
