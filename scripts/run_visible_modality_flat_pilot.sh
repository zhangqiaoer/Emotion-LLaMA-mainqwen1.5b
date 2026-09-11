#!/usr/bin/env bash
set -Eeuo pipefail

: "${DATASET:?必须指定 DATASET}"
: "${MODE:?必须指定 MODE=2 或 MODE=3}"
: "${TRAIN_JSON:?必须指定 TRAIN_JSON}"
: "${VALID_JSON:?必须指定 VALID_JSON}"
: "${MAPPING:?必须指定 MAPPING}"
: "${FEATURE_ROOT:?必须指定 FEATURE_ROOT}"

REPO=/home/zy/mywork/Emotion-LLaMA-mainqwen
CKPT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints
SEEDS="${SEEDS:-42,111,1111}"
OUT="${OUT:-$CKPT/visible_modality_flat_pilot/$DATASET-mode$MODE-seeds-${SEEDS//,/-}}"

if [[ "$MODE" == 2 ]]; then
  TRAIN_VISIBLE="$FEATURE_ROOT/trainvideo"; VALID_VISIBLE="$FEATURE_ROOT/validvideo"
elif [[ "$MODE" == 3 ]]; then
  TRAIN_VISIBLE="$FEATURE_ROOT/trainaudio"; VALID_VISIBLE="$FEATURE_ROOT/validaudio"
else
  echo "MODE 只能是 2 或 3" >&2; exit 2
fi
mkdir -p "$OUT"

CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" PYTHONNOUSERSITE=1 \
  /home/zy/anaconda3/envs/qwensth/bin/python "$REPO/scripts/run_visible_modality_flat_pilot.py" \
  --train-json "$TRAIN_JSON" --valid-json "$VALID_JSON" --mapping "$MAPPING" \
  --train-visible-dir "$TRAIN_VISIBLE" --valid-visible-dir "$VALID_VISIBLE" --mode "$MODE" \
  --text-model /home/zy/mywork/pretrainedModels/multilingual-e5-base \
  --output-dir "$OUT" --device cuda --seeds "$SEEDS" \
  2>&1 | tee "$OUT/run.log"
