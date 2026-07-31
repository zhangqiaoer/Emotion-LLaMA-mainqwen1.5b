#!/usr/bin/env bash
set -Eeuo pipefail

# Train the TGRF w/o SFT-anchor ablation on representative MOSI modes.
# This does not modify the loss implementation: it only sets grpo_sft_coef=0.
#
# Usage:
#   GPU_ID=3 bash scripts/run_mosi_no_sft_anchor_modes.sh
#
# Resume behavior:
#   Existing mode directories containing checkpoint_best.pth are skipped.

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-3}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_grpo.yaml}"
SFT_ROOT="${SFT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b}"
RUN_ROOT="${RUN_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-no-sft-anchor}"
MODE_ORDER="${MODE_ORDER:-6 2 3}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$RUN_ROOT"

select_sft_checkpoint() {
  local mode_dir="$1"
  "$PYTHON_BIN" - "$mode_dir" <<'PY'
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
    log_path = os.path.join(os.path.dirname(checkpoint), "log.txt")
    best = float("-inf")
    if os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                value = row.get("valid_agg_metrics", row.get("valid_Corr")) if isinstance(row, dict) else None
                if value is not None:
                    try:
                        best = max(best, float(value))
                    except (TypeError, ValueError):
                        pass
    ranked.append((best, os.path.getmtime(checkpoint), checkpoint))

ranked.sort(reverse=True)
print(ranked[0][2])
PY
}

for mode in $MODE_ORDER; do
  output_dir="$RUN_ROOT/mode${mode}"
  if [[ "$SKIP_EXISTING" == "1" ]] \
    && find "$output_dir" -type f -name checkpoint_best.pth -print -quit 2>/dev/null | rg -q .; then
    echo "[SKIP] Existing checkpoint: mode${mode}"
    continue
  fi

  if ! sft_ckpt="$(select_sft_checkpoint "$SFT_ROOT/mode${mode}")"; then
    echo "[ERROR] No SFT checkpoint for mode${mode}: $SFT_ROOT/mode${mode}" >&2
    exit 1
  fi

  mkdir -p "$output_dir"
  echo "===== MOSI TGRF w/o SFT anchor: mode${mode} ====="
  echo "SFT checkpoint: $sft_ckpt"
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
      run.resume_ckpt_path="$sft_ckpt" \
      run.resume_reset_epoch=true \
      run.grpo_sft_coef=0.0 \
      run.seed="$SEED" \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$RUN_ROOT/mode${mode}.log"
done

echo "All requested no-SFT-anchor runs completed."
