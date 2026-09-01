#!/usr/bin/env bash
set -Eeuo pipefail

# Controlled Standard-GRPO comparison against TGRF on MOSI m2/m3/m6.
# Standard GRPO uses batch=1 with four-step gradient accumulation by default,
# and 2200 iterations, matching TGRF's effective batch and 550 updates/epoch.

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-0}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_standard_grpo.yaml}"
SFT_ROOT="${SFT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b}"
RUN_ROOT="${RUN_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-standard-grpo-matched}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
SEED="${SEED:-42}"
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-1}"
ACCUM_GRAD_ITERS="${ACCUM_GRAD_ITERS:-4}"
ITERS_PER_EPOCH="${ITERS_PER_EPOCH:-2200}"
# 多随机种子冒烟只跑 1 epoch，正式实验仍默认 5 epoch；通过环境变量覆盖，
# 避免为了冒烟复制一份会逐渐漂移的 Standard-GRPO 配置。
MAX_EPOCH="${MAX_EPOCH:-5}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$RUN_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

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
    && find "$output_dir" -type f -name checkpoint_best.pth -print -quit 2>/dev/null | grep -q .; then
    echo "[SKIP] Existing checkpoint: mode${mode}"
    continue
  fi

  if ! sft_ckpt="$(select_sft_checkpoint "$SFT_ROOT/mode${mode}")"; then
    echo "[ERROR] No SFT checkpoint for mode${mode}: $SFT_ROOT/mode${mode}" >&2
    exit 1
  fi

  mkdir -p "$output_dir"
  echo "===== MOSI matched Standard GRPO: mode${mode} ====="
  echo "SFT checkpoint: $sft_ckpt"
  echo "Effective batch: $((PER_DEVICE_BATCH * ACCUM_GRAD_ITERS))"
  echo "Output:          $output_dir"

  if [[ "$DRY_RUN" == "1" ]]; then
    continue
  fi

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
      "$PYTHON_BIN" train_standard_grpo.py \
      --cfg-path "$CFG_PATH" \
      --options \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      datasets.mosi_imagination.batch_size="$PER_DEVICE_BATCH" \
      run.resume_ckpt_path="$sft_ckpt" \
      run.resume_reset_epoch=true \
      run.accum_grad_iters="$ACCUM_GRAD_ITERS" \
      run.init_lr=5e-6 \
      run.min_lr=5e-7 \
      run.warmup_lr=5e-7 \
      run.weight_decay=0.05 \
      run.max_epoch="$MAX_EPOCH" \
      run.num_workers=6 \
      run.iters_per_epoch="$ITERS_PER_EPOCH" \
      run.warmup_steps=100 \
      run.grpo_num_generations=4 \
      run.grpo_max_new_tokens=256 \
      run.grpo_temperature=0.9 \
      run.grpo_top_p=0.95 \
      run.grpo_clip_eps=0.2 \
      run.grpo_beta=0.0 \
      run.grpo_reward_scale=1.0 \
      run.grpo_format_bonus=0.1 \
      run.grpo_length_bonus=0.02 \
      run.grpo_similarity_scale=0.2 \
      run.grpo_similarity_min_tokens=3 \
      run.grpo_sft_coef=0.05 \
      run.seed="$SEED" \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$RUN_ROOT/mode${mode}.log"
done

echo "All requested matched Standard-GRPO runs completed."
