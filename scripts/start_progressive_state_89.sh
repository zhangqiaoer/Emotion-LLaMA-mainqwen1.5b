#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
PYTHON_BIN="/mnt/disk1/zy/miniconda3/envs/qwensth/bin/python"
STAGE1_CKPT="/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosi-qwen1.5b-spi-temporal-mean-formal/mode3/20260918145743/checkpoint_best.pth"
OBSERVED_SCORE_PATH="${OBSERVED_SCORE_PATH:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/mosi-observed-only-scores/mode3/all_scores.json}"
PROGRESS_WEIGHT="${PROGRESS_WEIGHT:-0.2}"
RUN_TAG="${RUN_TAG:-progressive-task-reward-m3-$(date +%Y%m%d-%H%M%S)}"
SESSION_NAME="${SESSION_NAME:-${RUN_TAG}}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/mosi-trajectory-grpo/${RUN_TAG}}"
LOG_FILE="${LOG_FILE:-${PROJECT_DIR}/${RUN_TAG}.log}"

cd "${PROJECT_DIR}"

if [[ -e "${OUTPUT_DIR}/run_config.json" ]]; then
  echo "输出目录已存在运行记录，请更换 RUN_TAG 或显式使用 resume：${OUTPUT_DIR}" >&2
  exit 1
fi
if pgrep -af "train_mosi_trajectory.py.*${OUTPUT_DIR}" >/dev/null; then
  echo "${RUN_TAG} is already running:"
  pgrep -af "train_mosi_trajectory.py.*${OUTPUT_DIR}"
  exit 0
fi

command -v tmux >/dev/null || { echo "未找到 tmux" >&2; exit 1; }
command=(env CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" \
  PYTHON_BIN="${PYTHON_BIN}" \
  GPU_ID="${GPU_ID:-0}" ROUTE=trajectory MODE=3 \
  STAGE1_CKPT="${STAGE1_CKPT}" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  RUN_TAG="${RUN_TAG}" \
  bash scripts/run_mosi_trajectory_grpo.sh \
    --reflection-weight 0.0 \
    --observed-score-path "${OBSERVED_SCORE_PATH}" \
    --semantic-weight 0.3 \
    --progress-weight "${PROGRESS_WEIGHT}" \
    --task-weight 1.0 \
    --polarity-weight 0.2 \
    --intensity-weight 0.2 \
    --format-weight 0.05 \
    --cold-start-epochs 2 \
    --max-new-tokens 320 \
    "$@")
printf -v quoted '%q ' "${command[@]}"
tmux new-session -d -s "${SESSION_NAME}" "cd $(printf %q "${PROJECT_DIR}") && exec ${quoted} > $(printf %q "${LOG_FILE}") 2>&1"

echo "started tmux=${SESSION_NAME}"
echo "log=${LOG_FILE}"
echo "output=${OUTPUT_DIR}"
