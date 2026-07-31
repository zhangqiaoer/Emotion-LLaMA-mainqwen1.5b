#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/disk1/zy/Emotion-LLaMA-mainqwen}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"

MODEL_NAME="qwen2.5-7b"
MODEL_DIR="$CHECKPOINT_ROOT/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master"
CFG_PATH="$PROJECT_ROOT/param_scale_mosi_sft/configs/qwen2_5_7b_mosi_sft.yaml"

GPU_ID="${GPU_ID:-0}"
MODE_ORDER="${MODE_ORDER:-0 2 3 6 1 4 5}"
RUN_ROOT="${RUN_ROOT:-$CHECKPOINT_ROOT/save_checkpoint-mosi-${MODEL_NAME}-sft}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT/logs}"

if [ ! -d "$MODEL_DIR" ]; then
    echo "[ERROR] Model directory does not exist: $MODEL_DIR"
    exit 1
fi

if find "$MODEL_DIR" -name "*.incomplete" | grep -q .; then
    echo "[ERROR] Model directory has incomplete files: $MODEL_DIR"
    find "$MODEL_DIR" -name "*.incomplete"
    echo "[HINT] Finish downloading Qwen2.5-7B-Instruct before running this script."
    exit 1
fi

mkdir -p "$RUN_ROOT" "$LOG_DIR"
cd "$PROJECT_ROOT"

echo "[INFO] Project: $PROJECT_ROOT"
echo "[INFO] Config:  $CFG_PATH"
echo "[INFO] Model:   $MODEL_DIR"
echo "[INFO] Output:  $RUN_ROOT"
echo "[INFO] Modes:   $MODE_ORDER"
echo "[INFO] GPU:     $GPU_ID"

for mode in $MODE_ORDER; do
    output_dir="$RUN_ROOT/mode${mode}"
    log_file="$LOG_DIR/mode${mode}.log"

    mkdir -p "$output_dir"
    echo "===== Running MOSI SFT ${MODEL_NAME} missing_mode=${mode} ====="
    echo "Output: $output_dir"
    echo "Log:    $log_file"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python train.py \
        --cfg-path "$CFG_PATH" \
        --options \
        datasets.mosi_imagination.build_info.missing_mode="$mode" \
        run.output_dir="$output_dir" \
        2>&1 | tee "$log_file"

    echo "===== Finished MOSI SFT ${MODEL_NAME} missing_mode=${mode} ====="
done
