#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosi-qwen1.5b-v2grpo}"
VALID_JSON="${VALID_JSON:-/home/zy/mywork/cmumosi-process/valid/valid.json}"
MODE_ORDER="${MODE_ORDER:-0 1 2 3 4 5 6}"

cd "$PROJECT_ROOT"

for mode in $MODE_ORDER; do
    mode_dir="$CKPT_ROOT/mode${mode}"
    if [[ ! -d "$mode_dir" ]]; then
        echo "[skip] mode${mode}: not found: $mode_dir" >&2
        continue
    fi

    echo "===== Extracting v2GRPO mode${mode} ====="
    python3 scripts/extract_best_epoch_results.py \
        "$mode_dir" \
        --valid-json "$VALID_JSON"
done

