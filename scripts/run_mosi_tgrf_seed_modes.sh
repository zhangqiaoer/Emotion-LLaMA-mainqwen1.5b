#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI 正式 token-Jaccard TGRF 多随机种子入口。
# 每个 TGRF seed 只允许从同 seed 的 SPI-SFT validation-best 初始化，
# 防止把 seed42 的 SFT 初始化混入新的生成阶段复现实验。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-0}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_grpo.yaml}"
SFT_ROOT="${SFT_ROOT:?必须指定同 seed 的 SFT_ROOT}"
RUN_ROOT="${RUN_ROOT:?必须指定独立的 TGRF RUN_ROOT}"
MODE_ORDER="${MODE_ORDER:-6}"
SEED="${SEED:?必须指定 SEED}"
MAX_EPOCH="${MAX_EPOCH:-5}"
ITERS_PER_EPOCH="${ITERS_PER_EPOCH:-550}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

select_sft_checkpoint() {
  "$PYTHON_BIN" - "$1" <<'PY'
import glob
import json
import os
import sys

ranked = []
for checkpoint in glob.glob(os.path.join(sys.argv[1], "20*", "checkpoint_best.pth")):
    best = float("-inf")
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
                try:
                    best = max(best, float(value))
                except (TypeError, ValueError):
                    pass
    ranked.append((best, os.path.getmtime(checkpoint), checkpoint))
if not ranked:
    raise SystemExit(2)
print(max(ranked)[2])
PY
}

[[ -f "$CFG_PATH" ]] || fail "缺少 TGRF 配置：$CFG_PATH"
mkdir -p "$RUN_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

for mode in $MODE_ORDER; do
  output_dir="$RUN_ROOT/mode${mode}"
  log_file="$RUN_ROOT/mode${mode}.log"
  if [[ "$SKIP_EXISTING" == "1" ]] \
    && find "$output_dir" -type f -name checkpoint_best.pth -print -quit 2>/dev/null | grep -q .; then
    echo "[SKIP] 已存在 TGRF checkpoint：seed=${SEED} mode=${mode}"
    continue
  fi
  sft_checkpoint="$(select_sft_checkpoint "$SFT_ROOT/mode${mode}")" \
    || fail "找不到同 seed SPI-SFT checkpoint：$SFT_ROOT/mode${mode}"

  mkdir -p "$output_dir"
  echo "===== MOSI TGRF seed=${SEED} mode=${mode} ====="
  echo "SFT checkpoint: $sft_checkpoint"
  echo "Epochs:         $MAX_EPOCH"
  echo "Output:         $output_dir"
  if [[ "$DRY_RUN" == "1" ]]; then
    continue
  fi

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
      "$PYTHON_BIN" train.py \
      --cfg-path "$CFG_PATH" \
      --options \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      run.resume_ckpt_path="$sft_checkpoint" \
      run.resume_reset_epoch=true \
      run.max_epoch="$MAX_EPOCH" \
      run.iters_per_epoch="$ITERS_PER_EPOCH" \
      run.seed="$SEED" \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$log_file"
done

echo "MOSI TGRF seed=${SEED} 队列完成。"
