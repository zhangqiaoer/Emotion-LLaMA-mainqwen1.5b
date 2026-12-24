#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-3}"
CFG_PATH="${CFG_PATH:-train_configs/qwenmosei_grpo.yaml}"
MODE_ORDER="${MODE_ORDER:-1 4 5}"
SFT_ROOT="${SFT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosei-qwen1.5b-full}"
RUN_ROOT="${RUN_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosei-qwen1.5b-grpo-full }"
LOG_DIR="${LOG_DIR:-$RUN_ROOT}"

mkdir -p "$RUN_ROOT" "$LOG_DIR"

for mode in $MODE_ORDER; do
    sft_mode_dir="$SFT_ROOT/mode${mode}"

    best_ckpt="$(ls -t "$sft_mode_dir"/*/checkpoint_best.pth 2>/dev/null | head -n 1 || true)"
    last_ckpt="$(ls -t "$sft_mode_dir"/*/checkpoint_last.pth "$sft_mode_dir"/*/checkpoint_*.pth 2>/dev/null | head -n 1 || true)"
    resume_ckpt="${best_ckpt:-$last_ckpt}"

    if [[ -z "$resume_ckpt" ]]; then
        echo "No checkpoint found under $sft_mode_dir" >&2
        exit 1
    fi

    output_dir="$RUN_ROOT/mode${mode}"
    log_file="$LOG_DIR/mode${mode}.log"

    mkdir -p "$output_dir"
    echo "===== Running MOSEI GRPO missing_mode=${mode} ====="
    echo "Resume: $resume_ckpt"
    echo "Output: $output_dir"
    echo "Log:    $log_file"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python train.py \
        --cfg-path "$CFG_PATH" \
        --options \
        datasets.mosi_imagination.build_info.missing_mode="$mode" \
        run.resume_ckpt_path="$resume_ckpt" \
        run.output_dir="$output_dir" \
        2>&1 | tee "$log_file"

    echo "===== Finished MOSEI GRPO missing_mode=${mode} ====="
done
