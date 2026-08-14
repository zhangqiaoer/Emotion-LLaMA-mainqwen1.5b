#!/usr/bin/env bash
set -Eeuo pipefail

# 对同一个残差 checkpoint 做三种只推理对照：
# normal 使用正确想象，zero 移除想象内容，shuffle 在批内错配想象内容。
# 三组共享模型参数、生成结果顺序和测试样本，唯一变量是 imagination 表示。
# relation_residual 会额外按 Direct -> Relation -> Residual 顺序恢复三段参数。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml}"
# 默认仍使用 MOSI；跨数据集包装脚本会显式传入 MOSEI/CH-SIMS 的数据键。
DATASET_KEY="${DATASET_KEY:-datasets.mosi_imagination}"
RESIDUAL_ROOT="${RESIDUAL_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-residual-only}"
WARMUP_ROOT="${WARMUP_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-direct-warmup}"
RELATION_ALIGN_ROOT="${RELATION_ALIGN_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-relation-align}"
# 分数瓶颈评测需要依次恢复 Direct、描述探针和瓶颈小头。
PROBE_ROOT="${PROBE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-imagination-description-probe}"
EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/gated_imagination_controls}"
GPU_ID="${GPU_ID:-3}"
MODE_ORDER="${MODE_ORDER:-6}"
CONTROLS="${CONTROLS:-normal zero shuffle}"
CHECKPOINT_KIND="${CHECKPOINT_KIND:-last}"
SPLIT="${SPLIT:-valid}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"
EXPORT_ORACLE_DIAGNOSTICS="${EXPORT_ORACLE_DIAGNOSTICS:-false}"
MODEL_STAGE="${MODEL_STAGE:-residual_only}"
FUSION_TYPE="${FUSION_TYPE:-concat}"
RELATION_RESIDUAL_FORM="${RELATION_RESIDUAL_FORM:-absolute}"
GLOBAL_SHUFFLE_PATH="${GLOBAL_SHUFFLE_PATH:-}"
OPPOSITE_SHUFFLE_PATH="${OPPOSITE_SHUFFLE_PATH:-}"
# external 对照显式读取与训练阶段相同的逐样本想象描述，避免把在线生成结果
# 与预先导出的 TGRF 描述混为一谈。
NORMAL_DESCRIPTION_PATH="${NORMAL_DESCRIPTION_PATH:-}"
# 开启后，想象描述在不含可见模态 prompt 的序列中由冻结 LLM 独立编码。
SEPARATE_IMAGINATION="${SEPARATE_IMAGINATION:-false}"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

select_checkpoint() {
  local mode_dir="$1" checkpoint_name
  case "$CHECKPOINT_KIND" in
    best) checkpoint_name="checkpoint_best.pth" ;;
    last) checkpoint_name="checkpoint_last.pth" ;;
    *) fail "CHECKPOINT_KIND 只能是 best 或 last，当前值：$CHECKPOINT_KIND" ;;
  esac
  find "$mode_dir" -mindepth 2 -maxdepth 2 -type f -name "$checkpoint_name" \
    -print0 | xargs -0 -r ls -t | head -n 1
}

is_complete() {
  [[ -f "$1" ]] && grep -qE "\[$SPLIT\].*Results:.*Corr" "$1"
}

[[ -f "$CFG_PATH" ]] || fail "配置文件不存在：$CFG_PATH"
mkdir -p "$EVAL_ROOT/_controller_logs"

for mode in $MODE_ORDER; do
  residual_checkpoint="$(select_checkpoint "$RESIDUAL_ROOT/mode${mode}")" \
    || fail "找不到 residual checkpoint：$RESIDUAL_ROOT/mode${mode}"
  # warmup 始终使用 validation Corr 选出的 best，作为三组共同的冻结 Direct 锚点。
  old_checkpoint_kind="$CHECKPOINT_KIND"
  CHECKPOINT_KIND=best
  warmup_checkpoint="$(select_checkpoint "$WARMUP_ROOT/mode${mode}")" \
    || fail "找不到 warmup checkpoint：$WARMUP_ROOT/mode${mode}"
  CHECKPOINT_KIND="$old_checkpoint_kind"
  LOAD_OPTIONS=(
    model.base_ckpt="$warmup_checkpoint"
    model.ckpt="$residual_checkpoint"
  )
  relation_checkpoint=""
  if [[ "$MODEL_STAGE" == "relation_residual" ]]; then
    # 关系门控预训练按约定使用最后一轮；情感残差仍由 CHECKPOINT_KIND 控制。
    CHECKPOINT_KIND=last
    relation_checkpoint="$(select_checkpoint "$RELATION_ALIGN_ROOT/mode${mode}")" \
      || fail "找不到 relation-align checkpoint：$RELATION_ALIGN_ROOT/mode${mode}"
    CHECKPOINT_KIND="$old_checkpoint_kind"
    LOAD_OPTIONS=(
      model.base_ckpt="$warmup_checkpoint"
      model.relation_ckpt="$relation_checkpoint"
      model.ckpt="$residual_checkpoint"
    )
  fi
  if [[ "$MODEL_STAGE" == "score_bottleneck" || "$MODEL_STAGE" == "score_direct_control" ]]; then
    # 描述探针按 validation Corr 选 best，瓶颈头仍由 CHECKPOINT_KIND 控制。
    CHECKPOINT_KIND=best
    relation_checkpoint="$(select_checkpoint "$PROBE_ROOT/mode${mode}")" \
      || fail "找不到描述探针 checkpoint：$PROBE_ROOT/mode${mode}"
    CHECKPOINT_KIND="$old_checkpoint_kind"
    LOAD_OPTIONS=(
      model.base_ckpt="$warmup_checkpoint"
      model.relation_ckpt="$relation_checkpoint"
      model.ckpt="$residual_checkpoint"
    )
  fi
  for control in $CONTROLS; do
    case "$control" in
      normal|external|zero|shuffle|global_shuffle|opposite_shuffle) ;;
      *) fail "未知对照条件：$control" ;;
    esac
    external_description_path=""
    if [[ "$control" == "external" ]]; then
      external_description_path="$NORMAL_DESCRIPTION_PATH"
    elif [[ "$control" == "global_shuffle" ]]; then
      external_description_path="$GLOBAL_SHUFFLE_PATH"
    elif [[ "$control" == "opposite_shuffle" ]]; then
      external_description_path="$OPPOSITE_SHUFFLE_PATH"
    fi
    if [[ "$control" == "external" || "$control" == "global_shuffle" || "$control" == "opposite_shuffle" ]]; then
      [[ -f "$external_description_path" ]] \
        || fail "$control 映射文件不存在：$external_description_path"
    fi

    output_dir="$EVAL_ROOT/$SPLIT/$CHECKPOINT_KIND/$control/mode${mode}"
    log_path="$EVAL_ROOT/_controller_logs/${SPLIT}_${CHECKPOINT_KIND}_${control}_mode${mode}.log"
    mkdir -p "$output_dir"
    if [[ "$SKIP_EXISTING" == "1" ]] && is_complete "$log_path"; then
      info "跳过已完成任务：$SPLIT / $CHECKPOINT_KIND / $control / mode${mode}"
      continue
    fi

    info "开始：$SPLIT / $CHECKPOINT_KIND / $control / mode${mode}"
    info "Direct 锚点：$warmup_checkpoint"
    if [[ -n "$relation_checkpoint" ]]; then
      info "中间阶段参数：$relation_checkpoint"
    fi
    info "Residual 参数：$residual_checkpoint"
    if [[ "$DRY_RUN" == "1" ]]; then
      continue
    fi
    (
      cd "$PROJECT_ROOT"
      CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 "$PYTHON_BIN" train.py \
        --cfg-path "$CFG_PATH" \
        --options \
        "${LOAD_OPTIONS[@]}" \
        model.use_grad_checkpoint=False \
        model.gated_training_stage="$MODEL_STAGE" \
        model.gated_fusion_type="$FUSION_TYPE" \
        model.gated_relation_residual_form="$RELATION_RESIDUAL_FORM" \
        model.gated_separate_imagination_encoding="$SEPARATE_IMAGINATION" \
        model.gated_imagination_control="$control" \
        model.gated_external_description_path="$external_description_path" \
        model.gated_export_oracle_diagnostics="$EXPORT_ORACLE_DIAGNOSTICS" \
        "$DATASET_KEY.build_info.missing_mode=$mode" \
        "$DATASET_KEY.build_info.include_sentiment_in_answer=False" \
        "$DATASET_KEY.build_info.splits=[train,$SPLIT]" \
        run.evaluate=True run.max_epoch=1 run.train_splits=[] run.valid_splits=[] \
        "run.test_splits=[\"$SPLIT\"]" run.distributed=False run.wandb_log=False \
        run.output_dir="$output_dir"
    ) 2>&1 | tee "$log_path"
    is_complete "$log_path" || fail "没有找到 $SPLIT Corr：$log_path"
  done
done

info "想象内容三联对照完成：$EVAL_ROOT"
