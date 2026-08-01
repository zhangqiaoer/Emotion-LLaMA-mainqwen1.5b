#!/usr/bin/env bash
set -Eeuo pipefail

# 对同一个 residual-only checkpoint 做三种只推理对照：
# normal 使用正确想象，zero 移除想象内容，shuffle 在批内错配想象内容。
# 三组共享模型参数、生成结果顺序和测试样本，唯一变量是 imagination 表示。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml}"
RESIDUAL_ROOT="${RESIDUAL_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-residual-only}"
WARMUP_ROOT="${WARMUP_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gated-direct-warmup}"
EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/gated_imagination_controls}"
GPU_ID="${GPU_ID:-3}"
MODE_ORDER="${MODE_ORDER:-6}"
CONTROLS="${CONTROLS:-normal zero shuffle}"
CHECKPOINT_KIND="${CHECKPOINT_KIND:-last}"
SPLIT="${SPLIT:-valid}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
EXPORT_ORACLE_DIAGNOSTICS="${EXPORT_ORACLE_DIAGNOSTICS:-false}"
MODEL_STAGE="${MODEL_STAGE:-residual_only}"
FUSION_TYPE="${FUSION_TYPE:-concat}"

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
    || fail "找不到 residual-only checkpoint：$RESIDUAL_ROOT/mode${mode}"
  # warmup 始终使用 validation Corr 选出的 best，作为三组共同的冻结 Direct 锚点。
  old_checkpoint_kind="$CHECKPOINT_KIND"
  CHECKPOINT_KIND=best
  warmup_checkpoint="$(select_checkpoint "$WARMUP_ROOT/mode${mode}")" \
    || fail "找不到 warmup checkpoint：$WARMUP_ROOT/mode${mode}"
  CHECKPOINT_KIND="$old_checkpoint_kind"
  for control in $CONTROLS; do
    case "$control" in
      normal|zero|shuffle) ;;
      *) fail "未知对照条件：$control" ;;
    esac

    output_dir="$EVAL_ROOT/$SPLIT/$CHECKPOINT_KIND/$control/mode${mode}"
    log_path="$EVAL_ROOT/_controller_logs/${SPLIT}_${CHECKPOINT_KIND}_${control}_mode${mode}.log"
    mkdir -p "$output_dir"
    if [[ "$SKIP_EXISTING" == "1" ]] && is_complete "$log_path"; then
      info "跳过已完成任务：$SPLIT / $CHECKPOINT_KIND / $control / mode${mode}"
      continue
    fi

    info "开始：$SPLIT / $CHECKPOINT_KIND / $control / mode${mode}"
    info "Direct 锚点：$warmup_checkpoint"
    info "Residual 参数：$residual_checkpoint"
    (
      cd "$PROJECT_ROOT"
      CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 "$PYTHON_BIN" train.py \
        --cfg-path "$CFG_PATH" \
        --options \
        model.base_ckpt="$warmup_checkpoint" \
        model.ckpt="$residual_checkpoint" \
        model.use_grad_checkpoint=False \
        model.gated_training_stage="$MODEL_STAGE" \
        model.gated_fusion_type="$FUSION_TYPE" \
        model.gated_imagination_control="$control" \
        model.gated_export_oracle_diagnostics="$EXPORT_ORACLE_DIAGNOSTICS" \
        datasets.mosi_imagination.build_info.missing_mode="$mode" \
        datasets.mosi_imagination.build_info.include_sentiment_in_answer=False \
        "datasets.mosi_imagination.build_info.splits=[train,$SPLIT]" \
        run.evaluate=True run.max_epoch=1 run.train_splits=[] run.valid_splits=[] \
        "run.test_splits=[\"$SPLIT\"]" run.distributed=False run.wandb_log=False \
        run.output_dir="$output_dir"
    ) 2>&1 | tee "$log_path"
    is_complete "$log_path" || fail "没有找到 $SPLIT Corr：$log_path"
  done
done

info "想象内容三联对照完成：$EVAL_ROOT"
