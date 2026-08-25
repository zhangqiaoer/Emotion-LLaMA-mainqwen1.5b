#!/usr/bin/env bash
# 只在最有希望的 m6 上生成 train split K=4 资产，用于训练可靠性选择器。
set -Eeuo pipefail

export PATH="/home/zy/anaconda3/bin:/usr/bin:/bin:$PATH"
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$CKPT_ROOT/mosi_tgrf_k4_reliability_train}"
LOG_ROOT="${LOG_ROOT:-$PROJECT_ROOT/logs/mosi_k4_train_selector_20260825}"
SESSION=mosi_k4_train_m6
mkdir -p "$LOG_ROOT"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "[ERROR] tmux 已存在，拒绝重复启动：$SESSION" >&2
  exit 1
fi

tmux new-session -d -s "$SESSION" \
  "cd '$PROJECT_ROOT' && MODE=6 GPU_ID=0 SPLIT=train RUN_GATE_CV=0 K=4 TOP_P=0.98 TEMPERATURE=1.20 REPETITION_PENALTY=1.10 SKIP_EXISTING=1 OUTPUT_ROOT='$OUTPUT_ROOT' bash scripts/run_mosi_k4_reliability_split_mode.sh > '$LOG_ROOT/mode6_train.log' 2>&1"
echo "[INFO] 已启动 $SESSION：GPU0，日志 $LOG_ROOT/mode6_train.log"
