#!/usr/bin/env bash
set -Eeuo pipefail

# 对已经按 validation Corr 选出的 MOSI 回归探针做真正 test split 评测。
# 本脚本只评测、不训练，也不会覆盖已有 checkpoint；完成后自动汇总 TSV。
# 示例：
#   GPU_ID=2 bash scripts/run_mosi_regression_probe_test_eval.sh
#   METHODS="probe_tgrf" MODES="6 2 3" GPU_ID=3 bash scripts/run_mosi_regression_probe_test_eval.sh

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml}"
GPU_ID="${GPU_ID:-2}"
METHODS="${METHODS:-probe_sft probe_tgrf}"
MODES="${MODES:-2 3 6}"
EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/regression_probe_test_eval}"
LOG_ROOT="$EVAL_ROOT/_controller_logs"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MIN_FREE_MB="${MIN_FREE_MB:-8000}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$EVAL_ROOT" "$LOG_ROOT"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

check_gpu() {
  local free_mb
  free_mb="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
    | sed -n "$((GPU_ID + 1))p" | tr -d '[:space:]')"
  [[ -n "$free_mb" ]] || fail "无法读取 GPU ${GPU_ID} 的空闲显存。"
  info "GPU ${GPU_ID} 空闲显存：${free_mb} MiB"
  (( free_mb >= MIN_FREE_MB )) \
    || fail "GPU ${GPU_ID} 至少需要 ${MIN_FREE_MB} MiB 空闲显存。"
}

resolve_method() {
  case "$1" in
    probe_sft)
      ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-probe-sft"
      ;;
    probe_tgrf)
      ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-probe-tgrf"
      ;;
    *) fail "未知方法：$1" ;;
  esac
  [[ -d "$ROOT" ]] || fail "checkpoint 根目录不存在：$ROOT"
}

select_checkpoint() {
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
        with open(log_path, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    value = row.get("valid_agg_metrics", row.get("valid_Corr"))
                    if value is not None:
                        best_valid = max(best_valid, float(value))
                except Exception:
                    pass
    ranked.append((best_valid, os.path.getmtime(checkpoint), checkpoint))

print(max(ranked)[2])
PY
}

is_complete() {
  [[ -f "$1" ]] && grep -qE '\[test\].*Results:.*Corr' "$1"
}

run_one() {
  local method="$1" mode="$2" checkpoint output_dir log_path
  resolve_method "$method"
  checkpoint="$(select_checkpoint "$ROOT/mode${mode}")" \
    || fail "找不到 validation-best checkpoint：$ROOT/mode${mode}"
  output_dir="$EVAL_ROOT/mosi/$method/mode${mode}"
  log_path="$LOG_ROOT/mosi_${method}_mode${mode}.log"
  mkdir -p "$output_dir"

  if [[ "$SKIP_EXISTING" == "1" ]] && is_complete "$log_path"; then
    info "跳过已完成评测：${method} / mode${mode}"
    return
  fi

  info "开始 test：${method} / mode${mode}"
  info "validation-best checkpoint：$checkpoint"
  [[ "$DRY_RUN" == "1" ]] && return

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 "$PYTHON_BIN" train.py \
      --cfg-path "$CFG_PATH" \
      --options \
      model.ckpt="$checkpoint" \
      model.use_grad_checkpoint=False \
      model.gated_training_stage=regression_probe \
      model.gated_lambda_sent=1.0 \
      model.gated_lambda_desc=0.0 \
      model.gated_lambda_cons=0.0 \
      model.gated_lambda_cf=0.0 \
      model.gated_lambda_align=0.0 \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      datasets.mosi_imagination.build_info.include_sentiment_in_answer=False \
      'datasets.mosi_imagination.build_info.splits=[train,test]' \
      run.evaluate=True run.max_epoch=1 run.train_splits=[] run.valid_splits=[] \
      'run.test_splits=["test"]' run.distributed=False run.wandb_log=False \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$log_path"

  is_complete "$log_path" || fail "日志中没有找到 test Corr：$log_path"
  info "完成 test：${method} / mode${mode}"
}

write_summary() {
  "$PYTHON_BIN" - "$LOG_ROOT" "$EVAL_ROOT/test_metrics.tsv" <<'PY'
import ast
import glob
import os
import re
import sys

log_root, output_path = sys.argv[1:]
pattern = re.compile(r"mosi_(probe_sft|probe_tgrf)_mode([0-6])\.log$")
fields = ["MAE", "Corr", "Non0_Acc2", "Non0_F1", "Has0_Acc2", "Has0_F1"]
rows = []
for log_path in sorted(glob.glob(os.path.join(log_root, "*.log"))):
    match = pattern.search(log_path)
    if not match:
        continue
    result = None
    with open(log_path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if "[test]" not in line or "Results:" not in line:
                continue
            try:
                result = ast.literal_eval(line.split("Results:", 1)[1].strip())
            except Exception:
                pass
    if result is not None:
        rows.append([match.group(1), match.group(2)] + [result.get(key, "") for key in fields])

with open(output_path, "w", encoding="utf-8") as handle:
    handle.write("method\tmode\t" + "\t".join(fields) + "\n")
    for row in rows:
        handle.write("\t".join(map(str, row)) + "\n")
print(output_path)
PY
}

[[ -f "$CFG_PATH" ]] || fail "配置文件不存在：$CFG_PATH"
check_gpu
for method in $METHODS; do
  for mode in $MODES; do
    run_one "$method" "$mode"
  done
done
[[ "$DRY_RUN" == "1" ]] || write_summary
info "回归探针 test 评测完成：$EVAL_ROOT"
