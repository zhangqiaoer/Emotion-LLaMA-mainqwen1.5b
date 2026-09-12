#!/usr/bin/env bash
set -Eeuo pipefail
: "${DATASET:?}" "${MODE:?}" "${TRAIN_JSON:?}" "${VALID_JSON:?}" "${MAPPING:?}" "${FEATURE_ROOT:?}"
REPO=/home/zy/mywork/Emotion-LLaMA-mainqwen
CKPT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints
SEED="${SEED:-42}"; CF="${LAMBDA_CF:-0.2}"
OUT="${OUT:-$CKPT/visible_cf_residual_pilot/$DATASET-mode$MODE-seed$SEED-cf$CF}"
if [[ "$MODE" == 2 ]]; then TV="$FEATURE_ROOT/trainvideo"; VV="$FEATURE_ROOT/validvideo"; else TV="$FEATURE_ROOT/trainaudio"; VV="$FEATURE_ROOT/validaudio"; fi
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" PYTHONNOUSERSITE=1 /home/zy/anaconda3/envs/qwensth/bin/python "$REPO/scripts/run_visible_cf_residual_pilot.py" \
 --train-json "$TRAIN_JSON" --valid-json "$VALID_JSON" --mapping "$MAPPING" --train-visible-dir "$TV" --valid-visible-dir "$VV" --mode "$MODE" \
 --text-model /home/zy/mywork/pretrainedModels/multilingual-e5-base \
 --direct-checkpoint "$CKPT/visible_modality_flat_pilot/$DATASET-mode$MODE-seeds-42-111-1111/direct_seed$SEED.pth" \
 --output-dir "$OUT" --device cuda --seed "$SEED" --lambda-cf "$CF" 2>&1 | tee "$OUT/run.log"
