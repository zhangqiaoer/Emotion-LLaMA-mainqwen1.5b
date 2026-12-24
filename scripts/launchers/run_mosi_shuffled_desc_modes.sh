#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-1}"
CFG_PATH="${CFG_PATH:-train_configs/qwenmosi_shuffled_desc.yaml}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
RUN_ROOT="${RUN_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosi-qwen1.5b-shuffled-desc-crossvideo}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT}"
SHUFFLE_OFFSET="${SHUFFLE_OFFSET:-1}"
SHUFFLE_STRATEGY="${SHUFFLE_STRATEGY:-cross_video}"

mkdir -p "$RUN_ROOT" "$LOG_DIR"

for mode in $MODE_ORDER; do
    output_dir="$RUN_ROOT/mode${mode}"
    log_file="$LOG_DIR/mode${mode}.log"

    mkdir -p "$output_dir"
    echo "===== Running MOSI shuffled-desc missing_mode=${mode} ====="
    echo "Output: $output_dir"
    echo "Log:    $log_file"
    echo "Shuffle offset: $SHUFFLE_OFFSET"
    echo "Shuffle strategy: $SHUFFLE_STRATEGY"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python train.py \
        --cfg-path "$CFG_PATH" \
        --options \
        datasets.mosi_shuffled_desc_sentiment.build_info.missing_mode="$mode" \
        datasets.mosi_shuffled_desc_sentiment.build_info.shuffle_offset="$SHUFFLE_OFFSET" \
        datasets.mosi_shuffled_desc_sentiment.build_info.shuffle_strategy="$SHUFFLE_STRATEGY" \
        run.output_dir="$output_dir" \
        2>&1 | tee "$log_file"

    echo "===== Finished MOSI shuffled-desc missing_mode=${mode} ====="
done
