#!/usr/bin/env bash
set -Eeuo pipefail

# 单个生成训练 seed 的严格串行队列：SPI-SFT -> matched Standard GRPO -> TGRF。
# 三种方法共享同一 seed、模式和 SFT 初始化；每个 Python 阶段正常退出后
# 才进入下一阶段，因此显存会随进程退出释放，不在常驻 SSH 进程内累计。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:?必须指定 SEED}"
MODE_ORDER="${MODE_ORDER:-6}"
RUN_BASE="${RUN_BASE:-$CKPT_ROOT/mosi_generation_multiseed_smoke}"
SFT_MAX_EPOCH="${SFT_MAX_EPOCH:-1}"
GRPO_MAX_EPOCH="${GRPO_MAX_EPOCH:-1}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

SEED_ROOT="$RUN_BASE/seed${SEED}"
SFT_ROOT="$SEED_ROOT/sft"
STANDARD_ROOT="$SEED_ROOT/standard_grpo"
TGRF_ROOT="$SEED_ROOT/tgrf"
mkdir -p "$SEED_ROOT"

echo "[$(date '+%F %T')] 开始生成阶段 seed=${SEED} mode=${MODE_ORDER} GPU=${GPU_ID}"
GPU_ID="$GPU_ID" SEED="$SEED" MODE_ORDER="$MODE_ORDER" \
RUN_ROOT="$SFT_ROOT" MAX_EPOCH="$SFT_MAX_EPOCH" \
SKIP_EXISTING="$SKIP_EXISTING" DRY_RUN="$DRY_RUN" \
bash "$PROJECT_ROOT/scripts/run_mosi_sft_seed_modes.sh"

if [[ "$DRY_RUN" == "1" ]]; then
  # dry-run 不会真的生成 SFT checkpoint，因此不能继续执行依赖 checkpoint 的
  # Standard GRPO/TGRF 选择逻辑；这里明确打印后续目录并正常结束。
  echo "DRY_RUN：SFT 完成后将依次运行 matched Standard GRPO 与 TGRF。"
  echo "DRY_RUN：Standard output=$STANDARD_ROOT"
  echo "DRY_RUN：TGRF output=$TGRF_ROOT"
  exit 0
fi

GPU_ID="$GPU_ID" SEED="$SEED" MODE_ORDER="$MODE_ORDER" \
SFT_ROOT="$SFT_ROOT" RUN_ROOT="$STANDARD_ROOT" MAX_EPOCH="$GRPO_MAX_EPOCH" \
SKIP_EXISTING="$SKIP_EXISTING" DRY_RUN="$DRY_RUN" \
bash "$PROJECT_ROOT/scripts/run_mosi_standard_grpo_matched_modes.sh"

GPU_ID="$GPU_ID" SEED="$SEED" MODE_ORDER="$MODE_ORDER" \
SFT_ROOT="$SFT_ROOT" RUN_ROOT="$TGRF_ROOT" MAX_EPOCH="$GRPO_MAX_EPOCH" \
SKIP_EXISTING="$SKIP_EXISTING" DRY_RUN="$DRY_RUN" \
bash "$PROJECT_ROOT/scripts/run_mosi_tgrf_seed_modes.sh"

echo "[$(date '+%F %T')] 生成阶段队列完成：seed=${SEED} mode=${MODE_ORDER}"
