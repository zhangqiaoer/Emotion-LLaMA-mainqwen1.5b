#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
CFG_PATH="${CFG_PATH:-train_configs/qwenmosei_direct.yaml}"
MODE_ORDER="${MODE_ORDER:-0}"
RUN_ROOT="${RUN_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosei-qwen1.5b-direct-full}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT}"

mkdir -p "$RUN_ROOT" "$LOG_DIR"

for mode in $MODE_ORDER; do
    output_dir="$RUN_ROOT/mode${mode}"
    log_file="$LOG_DIR/mode${mode}.log"

    mkdir -p "$output_dir"
    echo "===== Running MOSEI direct sentiment missing_mode=${mode} ====="
    echo "Output: $output_dir"
    echo "Log:    $log_file"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python train.py \
        --cfg-path "$CFG_PATH" \
        --options \
        datasets.mosi_direct_sentiment.build_info.missing_mode="$mode" \
        run.output_dir="$output_dir" \
        2>&1 | tee "$log_file"

    echo "===== Finished MOSEI direct sentiment missing_mode=${mode} ====="
done



