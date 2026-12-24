#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
CFG_PATH="${CFG_PATH:-train_configs/qwensims_standard_grpo.yaml}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
SFT_ROOT="${SFT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-sims-qwen1.5b-formatfix}"
RUN_ROOT="${RUN_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-sims-qwen1.5b-standard-grpo-v2}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT}"

mkdir -p "$RUN_ROOT" "$LOG_DIR"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

for mode in $MODE_ORDER; do
    sft_mode_dir="$SFT_ROOT/mode${mode}"

    best_ckpt="$(find "$sft_mode_dir" -type f -name checkpoint_best.pth -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"
    last_ckpt="$(find "$sft_mode_dir" -type f \( -name checkpoint_last.pth -o -name 'checkpoint_*.pth' \) -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"
    resume_ckpt="${best_ckpt:-$last_ckpt}"

    if [[ -z "$resume_ckpt" ]]; then
        echo "No checkpoint found under $sft_mode_dir" >&2
        exit 1
    fi

    output_dir="$RUN_ROOT/mode${mode}"
    log_file="$LOG_DIR/mode${mode}.log"

    mkdir -p "$output_dir"
    echo "===== Running SIMS standard GRPO missing_mode=${mode} ====="
    echo "Resume: $resume_ckpt"
    echo "Output: $output_dir"
    echo "Log:    $log_file"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python train_sims_standard_grpo.py \
        --cfg-path "$CFG_PATH" \
        --options \
        datasets.sims_imagination.build_info.missing_mode="$mode" \
        run.resume_ckpt_path="$resume_ckpt" \
        run.output_dir="$output_dir" \
        2>&1 | tee "$log_file"

    echo "===== Finished SIMS standard GRPO missing_mode=${mode} ====="
done

