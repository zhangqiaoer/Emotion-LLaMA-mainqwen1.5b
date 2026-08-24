#!/usr/bin/env bash
# 在两张卡上验证显式 RNG 重置：相同温度、不同 seed 必须生成不同的 MOSI m2 候选。
set -Eeuo pipefail

export PATH="/home/zy/anaconda3/bin:/usr/bin:/bin:$PATH"
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$CKPT_ROOT/mosi_sampling_seed_fix_smoke}"
LOG_ROOT="${LOG_ROOT:-$PROJECT_ROOT/logs/mosi_sampling_seed_fix_smoke_20260824}"
mkdir -p "$LOG_ROOT"

for item in "0:9901" "1:9902"; do
  gpu="${item%%:*}"
  seed="${item##*:}"
  session="mosi_seed_fix_s${seed}"
  log_path="$LOG_ROOT/$session.log"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "[ERROR] tmux 已存在，拒绝重复启动：$session" >&2
    exit 1
  fi
  tmux new-session -d -s "$session" \
    "cd '$PROJECT_ROOT' && GPU_ID='$gpu' TEMPERATURE=1.20 TOP_P=0.98 REPETITION_PENALTY=1.10 SEED='$seed' OUTPUT_ROOT='$OUTPUT_ROOT' bash scripts/run_mosi_sampling_temperature_candidate.sh > '$log_path' 2>&1"
  echo "[INFO] 已启动 $session：GPU$gpu，日志 $log_path"
done
