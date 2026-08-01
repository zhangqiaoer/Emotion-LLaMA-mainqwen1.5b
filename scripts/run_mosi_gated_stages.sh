#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI gated residual 两阶段训练：
#   STAGE=warmup：冻结 gate/residual，先训练可见模态 Direct 锚点；
#   STAGE=joint：旧探索实验，Direct 与 gate/residual 一起更新；
#   STAGE=residual：固定整个 Direct 路径，只训练 imagination gate/residual。
#   STAGE=residual_cf：在 residual 基础上约束打乱想象退回 Direct。
#   STAGE=relation：显式建模可见/想象语义关系并监督匹配 gate。
#
# 首次只建议跑 mode6 单种子：
#   STAGE=warmup GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=joint  GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=residual GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=residual_cf GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=relation GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml}"
GPU_ID="${GPU_ID:-3}"
MODE_ORDER="${MODE_ORDER:-6}"
STAGE="${STAGE:-warmup}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

SFT_ROOT="${SFT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b}"
WARMUP_ROOT="${WARMUP_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-direct-warmup}"
JOINT_ROOT="${JOINT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-joint}"
RESIDUAL_ROOT="${RESIDUAL_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-residual-only}"
RESIDUAL_CF_ROOT="${RESIDUAL_CF_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-residual-cf}"
RELATION_ROOT="${RELATION_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-relation}"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

select_checkpoint() {
  # 统一依据 validation Corr 选择起始 checkpoint，不接触 test 指标。
  "$PYTHON_BIN" - "$1" <<'PY'
import glob
import json
import os
import sys

mode_dir = sys.argv[1]
candidates = glob.glob(os.path.join(mode_dir, "20*", "checkpoint_best.pth"))
if not candidates:
    raise SystemExit(2)

ranked = []
for checkpoint in candidates:
    best_valid = float("-inf")
    log_path = os.path.join(os.path.dirname(checkpoint), "log.txt")
    if os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                value = row.get("valid_agg_metrics", row.get("valid_Corr"))
                if value is not None:
                    try:
                        best_valid = max(best_valid, float(value))
                    except (TypeError, ValueError):
                        pass
    ranked.append((best_valid, os.path.getmtime(checkpoint), checkpoint))

ranked.sort(reverse=True)
print(ranked[0][2])
PY
}

EXTRA_OPTIONS=()
case "$STAGE" in
  warmup)
    MODEL_STAGE="direct_warmup"
    ANCHOR_ROOT="$SFT_ROOT"
    RUN_ROOT="$WARMUP_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-8}"
    INIT_LR="${INIT_LR:-1e-5}"
    ;;
  joint)
    MODEL_STAGE="joint"
    ANCHOR_ROOT="$WARMUP_ROOT"
    RUN_ROOT="$JOINT_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-1e-5}"
    ;;
  residual)
    MODEL_STAGE="residual_only"
    ANCHOR_ROOT="$WARMUP_ROOT"
    RUN_ROOT="$RESIDUAL_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-5e-5}"
    EXTRA_OPTIONS=(
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
    )
    ;;
  residual_cf)
    MODEL_STAGE="residual_only"
    ANCHOR_ROOT="$WARMUP_ROOT"
    RUN_ROOT="$RESIDUAL_CF_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-5e-5}"
    EXTRA_OPTIONS=(
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf="${LAMBDA_CF:-0.5}"
      model.gated_cf_loss_type="${CF_LOSS_TYPE:-smooth_l1}"
      model.gated_fusion_type=concat
    )
    ;;
  relation)
    MODEL_STAGE="residual_relation"
    ANCHOR_ROOT="$WARMUP_ROOT"
    RUN_ROOT="$RELATION_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-5e-5}"
    EXTRA_OPTIONS=(
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf="${LAMBDA_CF:-1.0}"
      model.gated_lambda_align="${LAMBDA_ALIGN:-0.2}"
      model.gated_cf_loss_type=l1
      model.gated_fusion_type=relational
    )
    ;;
  *)
    fail "STAGE 只能是 warmup、joint、residual、residual_cf 或 relation，当前值：$STAGE"
    ;;
esac

[[ -f "$CFG_PATH" ]] || fail "配置文件不存在：$CFG_PATH"
[[ -d "$ANCHOR_ROOT" ]] || fail "起始 checkpoint 根目录不存在：$ANCHOR_ROOT"
mkdir -p "$RUN_ROOT"

for mode in $MODE_ORDER; do
  output_dir="$RUN_ROOT/mode${mode}"
  log_path="$RUN_ROOT/mode${mode}.log"

  if [[ "$SKIP_EXISTING" == "1" ]] \
    && find "$output_dir" -type f -name checkpoint_best.pth -print -quit 2>/dev/null \
      | grep -q .; then
    info "跳过已有 best checkpoint：$STAGE / mode${mode}"
    continue
  fi

  anchor_checkpoint="$(select_checkpoint "$ANCHOR_ROOT/mode${mode}")" \
    || fail "找不到起始 checkpoint：$ANCHOR_ROOT/mode${mode}"
  mkdir -p "$output_dir"

  info "阶段：$STAGE；mode：${mode}"
  info "起始 checkpoint：$anchor_checkpoint"
  info "输出目录：$output_dir"

  if [[ "$DRY_RUN" == "1" ]]; then
    continue
  fi

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
      "$PYTHON_BIN" train.py \
      --cfg-path "$CFG_PATH" \
      --options \
      model.ckpt="$anchor_checkpoint" \
      model.gated_training_stage="$MODEL_STAGE" \
      "${EXTRA_OPTIONS[@]}" \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      datasets.mosi_imagination.build_info.include_sentiment_in_answer=False \
      run.max_epoch="$MAX_EPOCH" \
      run.init_lr="$INIT_LR" \
      run.seed="$SEED" \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$log_path"
done

info "请求的 gated $STAGE 任务处理完成：$RUN_ROOT"
