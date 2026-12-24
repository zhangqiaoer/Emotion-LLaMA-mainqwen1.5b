#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-1}"
CFG_PATH="${CFG_PATH:-train_configs/qwenmosi_gt_desc.yaml}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
RUN_ROOT="${RUN_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosi-qwen1.5b-gt-desc}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT}"

mkdir -p "$RUN_ROOT" "$LOG_DIR"

for mode in $MODE_ORDER; do
    output_dir="$RUN_ROOT/mode${mode}"
    log_file="$LOG_DIR/mode${mode}.log"

    mkdir -p "$output_dir"
    echo "===== Running MOSI GT-desc upper bound missing_mode=${mode} ====="
    echo "Output: $output_dir"
    echo "Log:    $log_file"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python train.py \
        --cfg-path "$CFG_PATH" \
        --options \
        datasets.mosi_gt_desc_sentiment.build_info.missing_mode="$mode" \
        run.output_dir="$output_dir" \
        2>&1 | tee "$log_file"

    echo "===== Finished MOSI GT-desc upper bound missing_mode=${mode} ====="
done
