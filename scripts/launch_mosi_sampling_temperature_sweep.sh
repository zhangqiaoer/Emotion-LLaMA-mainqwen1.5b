#!/usr/bin/env bash
# 三卡并行完成 temperature=1.35/1.40、各两个随机种子的 MOSI m2 解码边界实验。
set -Eeuo pipefail

export PATH="/home/zy/anaconda3/bin:/usr/bin:/bin:$PATH"
PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
LOG_ROOT="${LOG_ROOT:-$PROJECT_ROOT/logs/mosi_sampling_temperature_sweep_20260824}"
mkdir -p "$LOG_ROOT"

launch() {
  local session="$1"
  local command="$2"
  local log_path="$LOG_ROOT/$session.log"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "[ERROR] tmux 已存在，拒绝重复启动：$session" >&2
    exit 1
  fi
  tmux new-session -d -s "$session" \
    "cd '$PROJECT_ROOT' && $command > '$log_path' 2>&1"
  echo "[INFO] 已启动 $session：$log_path"
}

# GPU0 串行执行两个任务；GPU1/2 各执行一个任务，避免占用已有负载的 GPU3。
launch mosi_temp_sweep_gpu0 \
  "GPU_ID=0 TEMPERATURE=1.35 SEED=9901 bash scripts/run_mosi_sampling_temperature_candidate.sh && GPU_ID=0 TEMPERATURE=1.40 SEED=9902 bash scripts/run_mosi_sampling_temperature_candidate.sh"
launch mosi_temp_sweep_gpu1 \
  "GPU_ID=1 TEMPERATURE=1.35 SEED=9902 bash scripts/run_mosi_sampling_temperature_candidate.sh"
launch mosi_temp_sweep_gpu2 \
  "GPU_ID=2 TEMPERATURE=1.40 SEED=9901 bash scripts/run_mosi_sampling_temperature_candidate.sh"
