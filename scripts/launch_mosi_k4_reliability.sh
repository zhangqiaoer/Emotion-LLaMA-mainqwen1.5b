#!/usr/bin/env bash
# 在三个独立 tmux 中启动 MOSI m2/m3/m6 的 K=4 多候选可靠性实验。
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
LOG_ROOT="${LOG_ROOT:-$PROJECT_ROOT/logs/mosi_k4_reliability_temp12_20260823}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$CKPT_ROOT/mosi_tgrf_k4_reliability_temp12}"
K="${K:-4}"
TOP_P="${TOP_P:-0.98}"
TEMPERATURE="${TEMPERATURE:-1.2}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.10}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
mkdir -p "$LOG_ROOT"

declare -A GPU_BY_MODE=( [2]=0 [3]=1 [6]=2 )

for mode in 2 3 6; do
  gpu="${GPU_BY_MODE[$mode]}"
  session="mosi_k4_reliability_m${mode}"
  log_path="$LOG_ROOT/mode${mode}.log"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "[ERROR] tmux 已存在，拒绝重复启动：$session" >&2
    exit 1
  fi
  # 将本轮解码配置写进 tmux 命令，避免已有 tmux server 丢失调用端环境变量。
  tmux new-session -d -s "$session" \
    "cd '$PROJECT_ROOT' && MODE='$mode' GPU_ID='$gpu' K='$K' TOP_P='$TOP_P' TEMPERATURE='$TEMPERATURE' REPETITION_PENALTY='$REPETITION_PENALTY' SKIP_EXISTING='$SKIP_EXISTING' OUTPUT_ROOT='$OUTPUT_ROOT' bash scripts/run_mosi_k4_reliability_mode.sh > '$log_path' 2>&1"
  echo "[INFO] 已启动 $session：GPU$gpu，日志 $log_path"
done
