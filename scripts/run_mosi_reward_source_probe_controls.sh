#!/usr/bin/env bash
set -Eeuo pipefail

# 正式 MOSI v2grpo 描述的样本对应性控制实验。
# External 使用当前样本的正确描述，Zero 移除描述表示，Global-shuffle
# 在 train/validation 各自 split 内无自配对错位。三组只恢复同一个
# validation-best TGRF probe，不重新训练，不对 test 推理或选模。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
GPU_ID="${GPU_ID:-0}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
CONTROLS="${CONTROLS:-external zero global_shuffle}"

DATASET=mosi \
PROJECT_ROOT="$PROJECT_ROOT" CKPT_ROOT="$CKPT_ROOT" \
GPU_ID="$GPU_ID" MODE_ORDER="$MODE_ORDER" CONTROLS="$CONTROLS" \
DIRECT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-direct" \
PROBE_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-reward-source-probe-tgrf" \
MAPPING_ROOT="$CKPT_ROOT/mosi_reward_source_description_maps/tgrf" \
CONTROL_MAP_ROOT="$CKPT_ROOT/mosi_reward_source_probe_control_maps/tgrf" \
EVAL_ROOT="$CKPT_ROOT/mosi_reward_source_probe_validation_controls/tgrf" \
SEED="${SEED:-42}" SKIP_EXISTING="${SKIP_EXISTING:-1}" \
DRY_RUN="${DRY_RUN:-0}" \
bash "$PROJECT_ROOT/scripts/run_secondary_description_probe_controls.sh"

