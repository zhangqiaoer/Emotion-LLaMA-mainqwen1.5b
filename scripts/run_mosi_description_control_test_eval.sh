#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI 描述对照组的正式 test-only 评测脚本。
#
# 评测对象：
#   1. gt_desc：输入与当前样本匹配的真实缺失模态描述；
#   2. shuffled_desc_crossvideo：输入来自其他视频的错配描述。
#
# 该脚本只读取已经由 validation 选出的 checkpoint_best.pth，不进行训练，
# 也不会覆盖原 checkpoint。所有测试结果写入独立的 EVAL_ROOT。
#
# 常用命令：
#   GPU_ID=3 MODE_ORDER="6 2 3" bash scripts/run_mosi_description_control_test_eval.sh
#   METHODS="gt_desc" GPU_ID=3 MODE_ORDER="2 3 6" bash scripts/run_mosi_description_control_test_eval.sh
#   DRY_RUN=1 bash scripts/run_mosi_description_control_test_eval.sh

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-3}"
METHODS="${METHODS:-gt_desc shuffled_desc_crossvideo}"
MODE_ORDER="${MODE_ORDER:-${MODES:-2 3 6}}"
EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/paper_description_control_test_eval}"
LOG_ROOT="$EVAL_ROOT/_controller_logs"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MIN_FREE_MB="${MIN_FREE_MB:-8000}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$EVAL_ROOT" "$LOG_ROOT"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

check_gpu() {
  local free_mb
  free_mb="$(
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
      | sed -n "$((GPU_ID + 1))p" \
      | tr -d '[:space:]'
  )"
  [[ -n "$free_mb" ]] || fail "无法读取 GPU ${GPU_ID} 的空闲显存。"
  info "GPU ${GPU_ID} 空闲显存：${free_mb} MiB。"
  (( free_mb >= MIN_FREE_MB )) \
    || fail "GPU ${GPU_ID} 至少需要 ${MIN_FREE_MB} MiB 空闲显存。"
}

resolve_method() {
  # 每个方法都使用它训练时完全一致的配置和 checkpoint 根目录。
  # shuffled 对照额外固定为跨视频错配，防止误用早期的同视频位移实验。
  EXTRA_OPTIONS=()
  case "$1" in
    gt_desc)
      CFG="$PROJECT_ROOT/train_configs/qwenmosi_gt_desc.yaml"
      DATASET_KEY="datasets.mosi_gt_desc_sentiment"
      ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-gt-desc"
      ;;
    shuffled_desc_crossvideo)
      CFG="$PROJECT_ROOT/train_configs/qwenmosi_shuffled_desc.yaml"
      DATASET_KEY="datasets.mosi_shuffled_desc_sentiment"
      ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-shuffled-desc-crossvideo"
      EXTRA_OPTIONS=(
        "${DATASET_KEY}.build_info.shuffle_strategy=cross_video"
        "${DATASET_KEY}.build_info.shuffle_offset=1"
      )
      ;;
    *)
      fail "不支持的方法：$1"
      ;;
  esac

  [[ -f "$CFG" ]] || fail "配置文件不存在：$CFG"
  [[ -d "$ROOT" ]] || fail "checkpoint 根目录不存在：$ROOT"
}

select_checkpoint() {
  # 只使用 validation 指标选择 checkpoint，绝不根据 test 结果挑模型。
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
                # 旧日志中可能混有合法 JSON 字符串/列表，只处理指标字典。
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

is_complete() {
  local controller_log="$1"
  [[ -f "$controller_log" ]] \
    && grep -qE '\[test\].*Results:.*Corr' "$controller_log"
}

run_one() {
  local method="$1"
  local mode="$2"
  local checkpoint output_dir controller_log

  resolve_method "$method"
  checkpoint="$(select_checkpoint "$ROOT/mode${mode}")" \
    || fail "找不到 validation-best checkpoint：${ROOT}/mode${mode}"
  output_dir="$EVAL_ROOT/mosi/$method/mode${mode}"
  controller_log="$LOG_ROOT/mosi_${method}_mode${mode}.log"
  mkdir -p "$output_dir"

  if [[ "$SKIP_EXISTING" == "1" ]] && is_complete "$controller_log"; then
    info "跳过已完成任务：${method} / mode${mode}"
    return
  fi

  info "准备评测：${method} / mode${mode}"
  info "Checkpoint：${checkpoint}"
  info "输出目录：${output_dir}"
  info "控制日志：${controller_log}"

  if [[ "$DRY_RUN" == "1" ]]; then
    info "DRY_RUN=1，仅检查路径和 checkpoint，不启动模型。"
    return
  fi

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
      "$PYTHON_BIN" train.py \
      --cfg-path "$CFG" \
      --options \
      model.ckpt="$checkpoint" \
      model.use_grad_checkpoint=False \
      "${DATASET_KEY}.build_info.missing_mode=${mode}" \
      "${DATASET_KEY}.build_info.splits=[train,test]" \
      "${EXTRA_OPTIONS[@]}" \
      run.evaluate=True \
      run.max_epoch=1 \
      run.train_splits=[] \
      run.valid_splits=[] \
      'run.test_splits=["test"]' \
      run.distributed=False \
      run.wandb_log=False \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$controller_log"

  is_complete "$controller_log" \
    || fail "进程结束，但日志中未找到 test Corr：${method} / mode${mode}"
  info "评测完成：${method} / mode${mode}"
}

write_summary() {
  # 从控制日志统一抽取论文常用指标，减少手工复制导致的错位。
  EVAL_ROOT="$EVAL_ROOT" "$PYTHON_BIN" - <<'PY'
import ast
import csv
import glob
import os
import re

root = os.environ["EVAL_ROOT"]
log_root = os.path.join(root, "_controller_logs")
pattern = re.compile(r"\[test\].*Results:\s*(\{.*\})")
records = []

for log_path in sorted(glob.glob(os.path.join(log_root, "mosi_*_mode*.log"))):
    name = os.path.basename(log_path)
    match_name = re.fullmatch(r"mosi_(.+)_mode(\d+)\.log", name)
    if not match_name:
        continue
    method, mode = match_name.groups()
    metrics = None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = pattern.search(line)
            if match:
                metrics = ast.literal_eval(match.group(1))
    if metrics is not None:
        records.append((method, int(mode), metrics))

columns = [
    "method",
    "mode",
    "Corr",
    "MAE",
    "Non0_Acc2",
    "Non0_F1",
    "Has0_Acc2",
    "Has0_F1",
    "Mult_acc_5",
    "Mult_Acc7",
]
summary_path = os.path.join(root, "test_metrics.tsv")
with open(summary_path, "w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
    writer.writeheader()
    for method, mode, metrics in sorted(records):
        row = {"method": method, "mode": mode}
        row.update({key: metrics.get(key, "") for key in columns[2:]})
        writer.writerow(row)

print(f"已汇总 {len(records)} 条结果：{summary_path}")
PY
}

if [[ "$DRY_RUN" != "1" ]]; then
  check_gpu
fi

for method in $METHODS; do
  for mode in $MODE_ORDER; do
    run_one "$method" "$mode"
  done
done

if [[ "$DRY_RUN" != "1" ]]; then
  write_summary
fi
info "全部请求已处理。评测根目录：$EVAL_ROOT"
