#!/usr/bin/env bash
set -Eeuo pipefail

# Stage 2 必须继承同一缺失模式的最佳 Stage 1，避免错配权重。
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  for candidate in \
    /home/zy/anaconda3/envs/qwensth/bin/python \
    /mnt/disk1/zy/miniconda3/envs/qwensth/bin/python; do
    [[ -x "$candidate" ]] && PYTHON_BIN="$candidate" && break
  done
fi
: "${PYTHON_BIN:?未找到 qwensth Python，请显式设置 PYTHON_BIN}"
GPU_ID="${GPU_ID:-0}"
MODE="${MODE:?MODE must be one of 1, 4, 5}"
case "$MODE" in 1|4|5) ;; *) echo "MODE 必须为 1/4/5" >&2; exit 2;; esac
STAGE1_ROOT="${STAGE1_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosi-qwen1.5b-spi-temporal-textdesc}"
STAGE1_CKPT="${STAGE1_CKPT:-$(find "$STAGE1_ROOT/mode$MODE" -name checkpoint_best.pth -type f | sort | tail -1)}"
test -n "$STAGE1_CKPT" && test -f "$STAGE1_CKPT" || { echo "缺少 m$MODE Stage 1 best checkpoint" >&2; exit 1; }
RUN_TAG="${RUN_TAG:-single-task-semantic-m${MODE}-seed${SEED:-42}}"
export PROJECT_ROOT PYTHON_BIN GPU_ID MODE STAGE1_CKPT RUN_TAG ROUTE=single REFLECTION_WEIGHT=0.0
exec "$PROJECT_ROOT/scripts/run_mosi_trajectory_grpo.sh" \
  --progress-weight 0.0 --semantic-weight "${SEMANTIC_WEIGHT:-0.1}" \
  --task-weight "${TASK_WEIGHT:-1.0}" --seed "${SEED:-42}" "$@"
