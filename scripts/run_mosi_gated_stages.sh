#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI 回归探针与 gated residual 分阶段训练：
#   STAGE=probe_sft：冻结 SFT-SPI 骨干，只训练同结构情感回归头；
#   STAGE=probe_tgrf：冻结 TGRF 骨干，只训练同结构情感回归头；
#   STAGE=finetune_direct：从 Direct 权重充分微调标准情感回归路径；
#   STAGE=finetune_sft：从 SPI-SFT 权重做完全相同的回归微调；
#   STAGE=finetune_tgrf：从 TGRF 权重做完全相同的回归微调；
#   STAGE=finetune_tgrf_mtl：在 TGRF 回归微调中保留描述辅助监督；
#   STAGE=warmup：冻结 gate/residual，先训练可见模态 Direct 锚点；
#   STAGE=joint：旧探索实验，Direct 与 gate/residual 一起更新；
#   STAGE=residual：固定整个 Direct 路径，只训练 imagination gate/residual。
#   STAGE=residual_cf：在 residual 基础上约束打乱想象退回 Direct。
#   STAGE=relation：旧版联合训练关系门控和残差，仅保留用于复现实验。
#   STAGE=relation_align：先只训练正确/错配想象的关系门控。
#   STAGE=relation_residual：加载关系门控后，只训练情感残差头。
#   STAGE=relation_cf：从非零残差 best 出发，用弱反事实约束抑制错配修正。
#   STAGE=relation_delta：用 r(v,z)-r(v,0) 强制残差依赖想象内容。
#   STAGE=relation_delta_cf：从 Delta best 出发，用弱反事实约束增强内容敏感性。
#
# 首次只建议跑 mode6 单种子：
#   STAGE=probe_sft GPU_ID=2 MODE_ORDER="6 2 3" bash scripts/run_mosi_gated_stages.sh
#   STAGE=probe_tgrf GPU_ID=3 MODE_ORDER="6 2 3" bash scripts/run_mosi_gated_stages.sh
#   STAGE=finetune_direct GPU_ID=0 MODE_ORDER="6 2 3" bash scripts/run_mosi_gated_stages.sh
#   STAGE=finetune_sft GPU_ID=1 MODE_ORDER="6 2 3" bash scripts/run_mosi_gated_stages.sh
#   STAGE=finetune_tgrf GPU_ID=2 MODE_ORDER="6 2 3" bash scripts/run_mosi_gated_stages.sh
#   STAGE=finetune_tgrf_mtl GPU_ID=3 MODE_ORDER="6 2 3" bash scripts/run_mosi_gated_stages.sh
#   STAGE=warmup GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=joint  GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=residual GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=residual_cf GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=relation GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=relation_align GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=relation_residual GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=relation_cf GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=relation_delta GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh
#   STAGE=relation_delta_cf GPU_ID=3 MODE_ORDER="6" bash scripts/run_mosi_gated_stages.sh

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml}"
# 数据集配置键默认保持 MOSI，不影响既有命令；MOSEI 与 CH-SIMS 的
# 自动化脚本会显式覆盖该值，从而复用完全相同的阶段和优化逻辑。
DATASET_KEY="${DATASET_KEY:-datasets.mosi_imagination}"
GPU_ID="${GPU_ID:-3}"
MODE_ORDER="${MODE_ORDER:-6}"
STAGE="${STAGE:-warmup}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

DIRECT_ROOT="${DIRECT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-direct}"
SFT_ROOT="${SFT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b}"
TGRF_ROOT="${TGRF_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-v2grpo}"
SFT_PROBE_ROOT="${SFT_PROBE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-probe-sft}"
TGRF_PROBE_ROOT="${TGRF_PROBE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-probe-tgrf}"
DIRECT_FINETUNE_ROOT="${DIRECT_FINETUNE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-direct}"
SFT_FINETUNE_ROOT="${SFT_FINETUNE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-sft}"
TGRF_FINETUNE_ROOT="${TGRF_FINETUNE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-tgrf}"
TGRF_MTL_FINETUNE_ROOT="${TGRF_MTL_FINETUNE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-tgrf-mtl}"
WARMUP_ROOT="${WARMUP_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-direct-warmup}"
JOINT_ROOT="${JOINT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-joint}"
RESIDUAL_ROOT="${RESIDUAL_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-residual-only}"
RESIDUAL_CF_ROOT="${RESIDUAL_CF_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-residual-cf}"
RELATION_ROOT="${RELATION_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-relation}"
RELATION_ALIGN_ROOT="${RELATION_ALIGN_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-relation-align}"
RELATION_RESIDUAL_ROOT="${RELATION_RESIDUAL_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-relation-residual}"
RELATION_CF_ROOT="${RELATION_CF_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-relation-cf}"
RELATION_DELTA_ROOT="${RELATION_DELTA_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-relation-delta}"
RELATION_DELTA_CF_ROOT="${RELATION_DELTA_CF_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-relation-delta-cf}"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

select_checkpoint() {
  # 情感阶段用 validation Corr 选 best；门控预训练没有情感改变量，改用最后一轮。
  "$PYTHON_BIN" - "$1" "${2:-best}" <<'PY'
import glob
import json
import os
import sys

mode_dir = sys.argv[1]
checkpoint_kind = sys.argv[2]
if checkpoint_kind not in {"best", "last"}:
    raise SystemExit(f"unknown checkpoint kind: {checkpoint_kind}")
checkpoint_name = f"checkpoint_{checkpoint_kind}.pth"
candidates = glob.glob(os.path.join(mode_dir, "20*", checkpoint_name))
if not candidates:
    raise SystemExit(2)

if checkpoint_kind == "last":
    print(max(candidates, key=os.path.getmtime))
    raise SystemExit(0)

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
  finetune_direct)
    MODEL_STAGE="direct_warmup"
    ANCHOR_ROOT="$DIRECT_ROOT"
    RUN_ROOT="$DIRECT_FINETUNE_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-1e-5}"
    # 指标恢复基线：只优化连续情感回归，不引入描述或残差监督。
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf=0.0
      model.gated_lambda_align=0.0
    )
    ;;
  finetune_sft)
    MODEL_STAGE="direct_warmup"
    ANCHOR_ROOT="$SFT_ROOT"
    RUN_ROOT="$SFT_FINETUNE_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-1e-5}"
    # 与 Direct/TGRF 组保持同一回归目标，仅替换为 SPI-SFT 初始化。
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf=0.0
      model.gated_lambda_align=0.0
    )
    ;;
  finetune_tgrf)
    MODEL_STAGE="direct_warmup"
    ANCHOR_ROOT="$TGRF_ROOT"
    RUN_ROOT="$TGRF_FINETUNE_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-1e-5}"
    # 检验 TGRF 想象训练形成的表示能否在充分微调后带来净增益。
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf=0.0
      model.gated_lambda_align=0.0
    )
    ;;
  finetune_tgrf_mtl)
    MODEL_STAGE="direct_warmup"
    ANCHOR_ROOT="$TGRF_ROOT"
    RUN_ROOT="$TGRF_MTL_FINETUNE_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-1e-5}"
    # 只额外保留描述辅助损失，判断回归阶段持续训练想象是否有帮助。
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc="${LAMBDA_DESC:-0.2}"
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf=0.0
      model.gated_lambda_align=0.0
    )
    ;;
  probe_sft)
    MODEL_STAGE="regression_probe"
    ANCHOR_ROOT="$SFT_ROOT"
    RUN_ROOT="$SFT_PROBE_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-20}"
    INIT_LR="${INIT_LR:-1e-4}"
    # 两组探针只允许起始骨干不同；损失、回归头和优化参数完全一致。
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf=0.0
      model.gated_lambda_align=0.0
    )
    ;;
  probe_tgrf)
    MODEL_STAGE="regression_probe"
    ANCHOR_ROOT="$TGRF_ROOT"
    RUN_ROOT="$TGRF_PROBE_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-20}"
    INIT_LR="${INIT_LR:-1e-4}"
    # TGRF 探针沿用与 SFT 探针完全相同的训练设置，保证可比性。
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf=0.0
      model.gated_lambda_align=0.0
    )
    ;;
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
  relation_align)
    MODEL_STAGE="relation_align"
    ANCHOR_ROOT="$WARMUP_ROOT"
    RUN_ROOT="$RELATION_ALIGN_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-4}"
    INIT_LR="${INIT_LR:-5e-5}"
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=0.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf=0.0
      model.gated_lambda_align="${LAMBDA_ALIGN:-1.0}"
      model.gated_fusion_type=relational
    )
    ;;
  relation_residual)
    MODEL_STAGE="relation_residual"
    ANCHOR_ROOT="$WARMUP_ROOT"
    RUN_ROOT="$RELATION_RESIDUAL_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-5e-5}"
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf=0.0
      model.gated_lambda_align=0.0
      model.gated_fusion_type=relational
    )
    ;;
  relation_cf)
    MODEL_STAGE="relation_residual"
    ANCHOR_ROOT="$WARMUP_ROOT"
    RUN_ROOT="$RELATION_CF_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-6}"
    INIT_LR="${INIT_LR:-1e-5}"
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf="${LAMBDA_CF:-0.2}"
      model.gated_lambda_align=0.0
      model.gated_cf_loss_type=smooth_l1
      model.gated_fusion_type=relational
    )
    ;;
  relation_delta)
    MODEL_STAGE="relation_residual"
    ANCHOR_ROOT="$WARMUP_ROOT"
    RUN_ROOT="$RELATION_DELTA_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-12}"
    INIT_LR="${INIT_LR:-5e-5}"
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf=0.0
      model.gated_lambda_align=0.0
      model.gated_fusion_type=relational
      model.gated_relation_residual_form=difference
    )
    ;;
  relation_delta_cf)
    MODEL_STAGE="relation_residual"
    ANCHOR_ROOT="$WARMUP_ROOT"
    RUN_ROOT="$RELATION_DELTA_CF_ROOT"
    MAX_EPOCH="${MAX_EPOCH:-6}"
    INIT_LR="${INIT_LR:-1e-5}"
    EXTRA_OPTIONS=(
      model.gated_lambda_sent=1.0
      model.gated_lambda_desc=0.0
      model.gated_lambda_cons=0.0
      model.gated_lambda_cf="${LAMBDA_CF:-0.1}"
      model.gated_lambda_align=0.0
      model.gated_cf_loss_type=smooth_l1
      model.gated_fusion_type=relational
      model.gated_relation_residual_form=difference
    )
    ;;
  *)
    fail "未知 STAGE：$STAGE"
    ;;
esac

[[ -f "$CFG_PATH" ]] || fail "配置文件不存在：$CFG_PATH"
[[ -d "$ANCHOR_ROOT" ]] || fail "起始 checkpoint 根目录不存在：$ANCHOR_ROOT"
mkdir -p "$RUN_ROOT"

for mode in $MODE_ORDER; do
  output_dir="$RUN_ROOT/mode${mode}"
  log_path="$RUN_ROOT/mode${mode}.log"

  completion_checkpoint="checkpoint_best.pth"
  if [[ "$STAGE" == "relation_align" ]]; then
    completion_checkpoint="checkpoint_last.pth"
  fi
  if [[ "$SKIP_EXISTING" == "1" ]] \
    && find "$output_dir" -type f -name "$completion_checkpoint" -print -quit 2>/dev/null \
      | grep -q .; then
    info "跳过已有 checkpoint：$STAGE / mode${mode}"
    continue
  fi

  anchor_checkpoint="$(select_checkpoint "$ANCHOR_ROOT/mode${mode}")" \
    || fail "找不到起始 checkpoint：$ANCHOR_ROOT/mode${mode}"
  LOAD_OPTIONS=(model.ckpt="$anchor_checkpoint")
  if [[ "$STAGE" == "relation_align" ]]; then
    # 门控阶段只叠加 Direct 锚点，本阶段产生的 checkpoint 只含匹配模块。
    LOAD_OPTIONS=(model.base_ckpt="$anchor_checkpoint" model.ckpt="")
  elif [[ "$STAGE" == "relation_residual" \
    || "$STAGE" == "relation_cf" \
    || "$STAGE" == "relation_delta" \
    || "$STAGE" == "relation_delta_cf" ]]; then
    relation_checkpoint="$(select_checkpoint "$RELATION_ALIGN_ROOT/mode${mode}" last)" \
      || fail "找不到关系门控 checkpoint：$RELATION_ALIGN_ROOT/mode${mode}"
    # 残差阶段按 Direct -> 关系门控的顺序恢复参数。
    LOAD_OPTIONS=(
      model.base_ckpt="$anchor_checkpoint"
      model.relation_ckpt="$relation_checkpoint"
      model.ckpt=""
    )
    info "关系门控 checkpoint：$relation_checkpoint"
    if [[ "$STAGE" == "relation_cf" ]]; then
      residual_checkpoint="$(select_checkpoint "$RELATION_RESIDUAL_ROOT/mode${mode}")" \
        || fail "找不到非零残差 checkpoint：$RELATION_RESIDUAL_ROOT/mode${mode}"
      # 弱反事实阶段必须从已经学好的非零残差开始，避免重新落入零解。
      LOAD_OPTIONS=(
        model.base_ckpt="$anchor_checkpoint"
        model.relation_ckpt="$relation_checkpoint"
        model.ckpt="$residual_checkpoint"
      )
      info "非零残差 checkpoint：$residual_checkpoint"
    elif [[ "$STAGE" == "relation_delta_cf" ]]; then
      delta_checkpoint="$(select_checkpoint "$RELATION_DELTA_ROOT/mode${mode}")" \
        || fail "找不到内容差分残差 checkpoint：$RELATION_DELTA_ROOT/mode${mode}"
      # 从已学会非零修正的 Delta 权重继续训练，仅用弱反事实项
      # 把错配描述的修正拉回 Direct，避免从零初始化重新坍缩。
      LOAD_OPTIONS=(
        model.base_ckpt="$anchor_checkpoint"
        model.relation_ckpt="$relation_checkpoint"
        model.ckpt="$delta_checkpoint"
      )
      info "内容差分残差 checkpoint：$delta_checkpoint"
    fi
  fi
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
      "${LOAD_OPTIONS[@]}" \
      model.gated_training_stage="$MODEL_STAGE" \
      "${EXTRA_OPTIONS[@]}" \
      "$DATASET_KEY.build_info.missing_mode=$mode" \
      "$DATASET_KEY.build_info.include_sentiment_in_answer=False" \
      run.max_epoch="$MAX_EPOCH" \
      run.init_lr="$INIT_LR" \
      run.seed="$SEED" \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$log_path"
done

info "请求的 gated $STAGE 任务处理完成：$RUN_ROOT"
