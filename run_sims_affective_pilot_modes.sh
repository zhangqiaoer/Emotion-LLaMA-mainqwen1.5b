#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
CFG_PATH="${CFG_PATH:-train_configs/qwensims_affective_pilot.yaml}"
MODE_ORDER="${MODE_ORDER:-3 6}"
RUN_ROOT="${RUN_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-sims-qwen1.5b-affective-pilot}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT}"

mkdir -p "$RUN_ROOT" "$LOG_DIR"

for mode in $MODE_ORDER; do
    output_dir="$RUN_ROOT/mode${mode}"
    log_file="$LOG_DIR/mode${mode}.log"

    mkdir -p "$output_dir"
    echo "===== Running SIMS affective pilot missing_mode=${mode} ====="
    echo "Output: $output_dir"
    echo "Log:    $log_file"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python train_sims_affective_pilot.py \
        --cfg-path "$CFG_PATH" \
        --options \
        datasets.sims_affective_pilot.build_info.missing_mode="$mode" \
        run.output_dir="$output_dir" \
        2>&1 | tee "$log_file"

    echo "===== Finished SIMS affective pilot missing_mode=${mode} ====="
done
