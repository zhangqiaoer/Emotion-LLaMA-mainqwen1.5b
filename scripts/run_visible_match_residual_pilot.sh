#!/usr/bin/env bash
set -Eeuo pipefail
: "${DATASET:?}" "${MODE:?}" "${TRAIN_JSON:?}" "${VALID_JSON:?}" "${MAPPING:?}" "${FEATURE_ROOT:?}"
REPO=/home/zy/mywork/Emotion-LLaMA-mainqwen
CKPT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints
SEED="${SEED:-42}"; CF="${LAMBDA_CF:-0.0}"; MATCH="${LAMBDA_MATCH:-0.1}"
EPOCHS="${EPOCHS:-80}"; TEMPERATURE="${MATCH_TEMPERATURE:-0.07}"
OUT="${OUT:-$CKPT/visible_match_residual_pilot/$DATASET-mode$MODE-seed$SEED-match$MATCH}"
if [[ "$MODE" == 2 ]]; then TV="$FEATURE_ROOT/trainvideo"; VV="$FEATURE_ROOT/validvideo"; else TV="$FEATURE_ROOT/trainaudio"; VV="$FEATURE_ROOT/validaudio"; fi
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" PYTHONNOUSERSITE=1 /home/zy/anaconda3/envs/qwensth/bin/python "$REPO/scripts/run_visible_match_residual_pilot.py" \
 --train-json "$TRAIN_JSON" --valid-json "$VALID_JSON" --mapping "$MAPPING" --train-visible-dir "$TV" --valid-visible-dir "$VV" --mode "$MODE" \
 --text-model /home/zy/mywork/pretrainedModels/multilingual-e5-base \
 --direct-checkpoint "$CKPT/visible_modality_flat_pilot/$DATASET-mode$MODE-seeds-42-111-1111/direct_seed$SEED.pth" \
 --output-dir "$OUT" --device cuda --seed "$SEED" --epochs "$EPOCHS" \
 --lambda-cf "$CF" --lambda-match "$MATCH" --match-temperature "$TEMPERATURE" 2>&1 | tee "$OUT/run.log"
