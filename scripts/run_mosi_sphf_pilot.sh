#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/zy/mywork/Emotion-LLaMA-mainqwen
CKPT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints
OUT="$CKPT/mosi_sphf_pilot/mode6-seed42"
mkdir -p "$OUT"

# 首轮只跑 seed42 验证机制；通过 Correct > Shuffle/Zero 门槛后再扩三种子。
CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" PYTHONNOUSERSITE=1 \
  /home/zy/anaconda3/envs/qwensth/bin/python "$REPO/scripts/run_mosi_sphf_pilot.py" \
  --train-json /home/zy/mywork/cmumosi-process/train/train.json \
  --valid-json /home/zy/mywork/cmumosi-process/valid/valid.json \
  --tgrf-map "$CKPT/dual_checkpoint_imagination_maps/mode6_train_valid.json" \
  --oracle-map "$CKPT/mosi_oracle_description_maps/mode6_train_valid.json" \
  --text-model /home/zy/mywork/pretrainedModels/multilingual-e5-base \
  --output-dir "$OUT" --device cuda --seeds 42 \
  2>&1 | tee "$OUT/run.log"
