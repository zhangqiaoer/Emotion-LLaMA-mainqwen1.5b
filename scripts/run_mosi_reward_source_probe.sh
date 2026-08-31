#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI reward-stage 描述信息性消融：
# 在完全相同的 Direct 主干、描述探针容量、数据划分和评价指标下，
# 仅替换缺失模态描述的生成来源，比较 SFT、参数匹配 Standard GRPO 与 TGRF。
# 此流程只导出 train/validation 描述，不读取 test，也不用评价集调参。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
METHOD="${METHOD:-}"
GPU_ID="${GPU_ID:-0}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
PHASE="${PHASE:-all}"
SEED="${SEED:-42}"
# 额外随机种子只需重训描述探针；RUN_TAG 隔离输出目录，
# 同时继续复用与 seed 42 完全相同的冻结描述映射。
RUN_TAG="${RUN_TAG:-}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

case "$METHOD" in
  sft)
    IMAGINATION_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b"
    DESCRIPTION_SOURCE="MOSI SFT validation-best generated descriptions"
    ;;
  standard_grpo)
    # matched 版与 TGRF 的训练资源和主要超参对齐，不使用早期废弃目录。
    IMAGINATION_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-standard-grpo-matched"
    DESCRIPTION_SOURCE="MOSI matched Standard-GRPO validation-best generated descriptions"
    ;;
  tgrf)
    # v2grpo 是已确认的 SPI-TGRF 正式 checkpoint，不使用 ref-grpo-v2。
    IMAGINATION_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-v2grpo"
    DESCRIPTION_SOURCE="MOSI SPI-TGRF v2grpo validation-best generated descriptions"
    ;;
  sentence_cosine)
    # Sentence-cosine 仅替换 TGRF 的 semantic reward，其他训练协议与正式版一致。
    # 接入同一冻结描述探针后，可与 Jaccard TGRF 做严格的任务信息性对照。
    IMAGINATION_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-sentence-cosine"
    DESCRIPTION_SOURCE="MOSI SPI-TGRF multilingual-E5 cosine validation-best generated descriptions"
    ;;
  no_sentiment|no_similarity|no_format|no_length)
    # 四个变体直接复用早已训练完成的 reward-ablation checkpoint；
    # 本阶段只在相同冻结探针协议下测量描述信息性，不重跑 GRPO。
    IMAGINATION_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-reward-ablation/$METHOD"
    DESCRIPTION_SOURCE="MOSI SPI-TGRF reward ablation ${METHOD} validation-best generated descriptions"
    ;;
  *)
    fail "METHOD 必须为 sft、standard_grpo、tgrf、sentence_cosine、no_sentiment、no_similarity、no_format 或 no_length，当前值：${METHOD:-<empty>}"
    ;;
esac

for required in \
  "$IMAGINATION_ROOT" \
  "$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-direct" \
  "$PROJECT_ROOT/scripts/run_mosi_dual_checkpoint_residual.sh"; do
  [[ -e "$required" ]] || fail "缺少前置资产：$required"
done

EXPORT_ROOT="$CKPT_ROOT/mosi_reward_source_description_export/$METHOD"
MAPPING_ROOT="$CKPT_ROOT/mosi_reward_source_description_maps/$METHOD"
PROBE_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-reward-source-probe-$METHOD"
if [[ -n "$RUN_TAG" ]]; then
  PROBE_ROOT="${PROBE_ROOT}-${RUN_TAG}"
fi

PROJECT_ROOT="$PROJECT_ROOT" CKPT_ROOT="$CKPT_ROOT" \
GPU_ID="$GPU_ID" MODE_ORDER="$MODE_ORDER" PHASE="$PHASE" \
IMAGINATION_ROOT="$IMAGINATION_ROOT" \
DESCRIPTION_SOURCE="$DESCRIPTION_SOURCE" \
DIRECT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-direct" \
PROBE_ROOT="$PROBE_ROOT" OUTPUT_ROOT="$PROBE_ROOT" \
EXPORT_ROOT="$EXPORT_ROOT" MAPPING_ROOT="$MAPPING_ROOT" \
MODEL_STAGE=imagination_probe SEPARATE_IMAGINATION=true \
MAX_EPOCH="${MAX_EPOCH:-12}" INIT_LR="${INIT_LR:-5e-5}" \
SEED="$SEED" SKIP_EXISTING="$SKIP_EXISTING" DRY_RUN="$DRY_RUN" \
bash "$PROJECT_ROOT/scripts/run_mosi_dual_checkpoint_residual.sh"
