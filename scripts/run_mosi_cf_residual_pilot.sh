#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/zy/mywork/Emotion-LLaMA-mainqwen
CKPT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints
OUT="$CKPT/mosi_cf_residual_pilot/mode6-seed${SEED:-42}-cf${LAMBDA_CF:-0.2}"
mkdir -p "$OUT"

CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" PYTHONNOUSERSITE=1 \
  /home/zy/anaconda3/envs/qwensth/bin/python "$REPO/scripts/run_mosi_cf_residual_pilot.py" \
  --train-json /home/zy/mywork/cmumosi-process/train/train.json \
  --valid-json /home/zy/mywork/cmumosi-process/valid/valid.json \
  --mapping "$CKPT/dual_checkpoint_imagination_maps/mode6_train_valid.json" \
  --text-model /home/zy/mywork/pretrainedModels/multilingual-e5-base \
  --direct-checkpoint "$CKPT/sphf_m6_three_datasets/mosi-seeds-42-111-1111/direct_seed${SEED:-42}.pth" \
  --output-dir "$OUT" --device cuda --seed "${SEED:-42}" --lambda-cf "${LAMBDA_CF:-0.2}" \
  2>&1 | tee "$OUT/run.log"
