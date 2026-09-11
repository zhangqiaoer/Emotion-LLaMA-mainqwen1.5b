#!/usr/bin/env bash
set -euo pipefail

REPO=/home/zy/mywork/Emotion-LLaMA-mainqwen
DATA=/home/zy/mywork/cmumosi-process
WAV=/home/zy/mywork/MOSI/wav
OUT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/mosi_modality_consistency_audit/opensmile-pitch-only-valid-seed42
mkdir -p "$OUT"

# 第一步只依赖 OpenSMILE，在 CPU 上复现描述构造时使用的六项真实声学统计量。
for SPLIT in train valid; do
  /home/zy/anaconda3/envs/audiodesc/bin/python "$REPO/scripts/extract_mosi_opensmile_targets.py" \
    --json "$DATA/$SPLIT/$SPLIT.json" --wav-root "$WAV" --output "$OUT/$SPLIT.json"
done

# 第二步冻结多语言 E5，仅训练轻量探针；GPU 只用于文本编码和小型 MLP。
CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" /home/zy/anaconda3/envs/qwensth/bin/python \
  "$REPO/scripts/audit_mosi_opensmile_audio_consistency.py" \
  --train "$OUT/train.json" --valid "$OUT/valid.json" \
  --text-model /home/zy/mywork/pretrainedModels/multilingual-e5-base \
  --output "$OUT/metrics.json" --device cuda --seed 42 \
  2>&1 | tee "$OUT/run.log"
