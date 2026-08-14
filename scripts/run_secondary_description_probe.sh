#!/usr/bin/env bash
set -Eeuo pipefail

# MOSEI/CH-SIMS description-only probe：
# 1. validation-best TGRF-MTL 仅根据可见模态导出 train/valid 描述；
# 2. validation-best Direct 提供相同主干初始化；
# 3. 冻结大模型，只训练读取描述的情感探针。
# 此流程不读取 test 标签、test 描述或 test 指标。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
DATASET="${DATASET:-sims}"
GPU_ID="${GPU_ID:-2}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
PHASE="${PHASE:-all}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

case "$DATASET" in
  mosei)
    CFG_PATH="$PROJECT_ROOT/train_configs/qwenmosei_gated.yaml"
    DATASET_KEY="datasets.mosi_imagination"
    PREFIX=mosei
    ;;
  sims)
    CFG_PATH="$PROJECT_ROOT/train_configs/qwensims_gated.yaml"
    DATASET_KEY="datasets.sims_imagination"
    PREFIX=sims
    ;;
  *) fail "DATASET 只能是 mosei 或 sims，当前值：$DATASET" ;;
esac

IMAGINATION_ROOT="$CKPT_ROOT/save_checkpoint-${PREFIX}-qwen1.5b-regression-ft-tgrf-mtl"
DIRECT_ROOT="$CKPT_ROOT/save_checkpoint-${PREFIX}-qwen1.5b-regression-ft-direct"
PROBE_ROOT="$CKPT_ROOT/save_checkpoint-${PREFIX}-qwen1.5b-imagination-description-probe"
EXPORT_ROOT="$CKPT_ROOT/${PREFIX}_dual_checkpoint_imagination_export"
MAPPING_ROOT="$CKPT_ROOT/${PREFIX}_dual_checkpoint_imagination_maps"

for path in "$CFG_PATH" "$IMAGINATION_ROOT" "$DIRECT_ROOT"; do
  [[ -e "$path" ]] || fail "缺少前置文件或目录：$path"
done

PROJECT_ROOT="$PROJECT_ROOT" CKPT_ROOT="$CKPT_ROOT" \
CFG_PATH="$CFG_PATH" DATASET_KEY="$DATASET_KEY" GPU_ID="$GPU_ID" \
MODE_ORDER="$MODE_ORDER" PHASE="$PHASE" MODEL_STAGE=imagination_probe \
IMAGINATION_ROOT="$IMAGINATION_ROOT" DIRECT_ROOT="$DIRECT_ROOT" \
PROBE_ROOT="$PROBE_ROOT" OUTPUT_ROOT="$PROBE_ROOT" \
EXPORT_ROOT="$EXPORT_ROOT" MAPPING_ROOT="$MAPPING_ROOT" \
MAX_EPOCH="${MAX_EPOCH:-12}" INIT_LR="${INIT_LR:-5e-5}" \
SEPARATE_IMAGINATION=true SEED="$SEED" SKIP_EXISTING="$SKIP_EXISTING" \
DRY_RUN="$DRY_RUN" \
bash "$PROJECT_ROOT/scripts/run_mosi_dual_checkpoint_residual.sh"
