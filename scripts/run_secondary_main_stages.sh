#!/usr/bin/env bash
set -Eeuo pipefail

# MOSEI/CH-SIMS 新路线主实验入口。只使用 train/valid：
#   direct：七种模式的连续情感回归主线；
#   tgrf_mtl：m2/m3/m6 的 TGRF 初始化 + 描述辅助监督。
# 完成后再独立运行 official test，防止 test 参与模型选择。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
DATASET="${DATASET:-mosei}"
PHASE="${PHASE:-direct}"
GPU_ID="${GPU_ID:-1}"
MODE_ORDER="${MODE_ORDER:-0 1 2 3 4 5 6}"
SEED="${SEED:-42}"
DRY_RUN="${DRY_RUN:-0}"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

case "$DATASET" in
  mosei)
    CFG_PATH="$PROJECT_ROOT/train_configs/qwenmosei_gated.yaml"
    DATASET_KEY="datasets.mosi_imagination"
    DIRECT_ROOT="$CKPT_ROOT/save_checkpoint-mosei-qwen1.5b-direct-full"
    SFT_ROOT="$CKPT_ROOT/save_checkpoint-mosei-qwen1.5b-full"
    # 正式 MOSEI TGRF 目录的历史名称包含尾部空格，动态查找避免手工路径错误。
    TGRF_ROOT="$(find "$CKPT_ROOT" -maxdepth 1 -type d -name 'save_checkpoint-mosei-qwen1.5b-grpo-full*' -print -quit)"
    DIRECT_FINETUNE_ROOT="$CKPT_ROOT/save_checkpoint-mosei-qwen1.5b-regression-ft-direct"
    TGRF_MTL_FINETUNE_ROOT="$CKPT_ROOT/save_checkpoint-mosei-qwen1.5b-regression-ft-tgrf-mtl"
    ;;
  sims)
    CFG_PATH="$PROJECT_ROOT/train_configs/qwensims_gated.yaml"
    DATASET_KEY="datasets.sims_imagination"
    DIRECT_ROOT="$CKPT_ROOT/save_checkpoint-sims-qwen1.5b-direct"
    SFT_ROOT="$CKPT_ROOT/save_checkpoint-sims-qwen1.5b-formatfix"
    TGRF_ROOT="$CKPT_ROOT/save_checkpoint-sims-qwen1.5b-grpo"
    DIRECT_FINETUNE_ROOT="$CKPT_ROOT/save_checkpoint-sims-qwen1.5b-regression-ft-direct"
    TGRF_MTL_FINETUNE_ROOT="$CKPT_ROOT/save_checkpoint-sims-qwen1.5b-regression-ft-tgrf-mtl"
    ;;
  *) fail "DATASET 只能是 mosei 或 sims，当前值：$DATASET" ;;
esac

case "$PHASE" in
  direct)
    STAGE=finetune_direct
    : "${MAX_EPOCH:=12}"
    ;;
  tgrf_mtl)
    STAGE=finetune_tgrf_mtl
    # 描述机制验证聚焦与 MOSI 完全相同的三种文本可见缺失模式。
    if [[ "$MODE_ORDER" == "0 1 2 3 4 5 6" ]]; then MODE_ORDER="2 3 6"; fi
    : "${MAX_EPOCH:=12}"
    ;;
  *) fail "PHASE 只能是 direct 或 tgrf_mtl，当前值：$PHASE" ;;
esac

[[ -n "$TGRF_ROOT" ]] || fail "找不到 $DATASET 的正式 TGRF checkpoint 根目录"

PROJECT_ROOT="$PROJECT_ROOT" CKPT_ROOT="$CKPT_ROOT" \
CFG_PATH="$CFG_PATH" DATASET_KEY="$DATASET_KEY" GPU_ID="$GPU_ID" \
MODE_ORDER="$MODE_ORDER" STAGE="$STAGE" SEED="$SEED" \
MAX_EPOCH="$MAX_EPOCH" DRY_RUN="$DRY_RUN" \
DIRECT_ROOT="$DIRECT_ROOT" SFT_ROOT="$SFT_ROOT" TGRF_ROOT="$TGRF_ROOT" \
DIRECT_FINETUNE_ROOT="$DIRECT_FINETUNE_ROOT" \
TGRF_MTL_FINETUNE_ROOT="$TGRF_MTL_FINETUNE_ROOT" \
bash "$PROJECT_ROOT/scripts/run_mosi_gated_stages.sh"
