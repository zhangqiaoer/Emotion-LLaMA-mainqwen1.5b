#!/usr/bin/env bash
# 对照实验：固定模式和随机种子，依次验证并训练 Direct 与增强分类监督。
set -euo pipefail
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
MODE=${1:?mode required}
PY=/home/zy/anaconda3/envs/qwensth/bin/python
ROOT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/qwen35-mosi-controlled
mkdir -p "$ROOT"
for VARIANT in direct weighted; do
  OUT="$ROOT/${VARIANT}-mode${MODE}"
  # 已完成实验不重复，烟雾失败不进入正式训练。
  if [[ -f "$OUT/COMPLETED" ]]; then continue; fi
  "$PY" train_qwen35_mosi_classification.py --mode "$MODE" --variant "$VARIANT" --smoke --output "${OUT}-smoke" > "${OUT}-smoke.log" 2>&1
  "$PY" train_qwen35_mosi_classification.py --mode "$MODE" --variant "$VARIANT" --epochs 6 --output "$OUT" > "${OUT}.log" 2>&1
done
