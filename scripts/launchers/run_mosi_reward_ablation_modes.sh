#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
CFG_PATH="${CFG_PATH:-train_configs/qwenmosi_grpo.yaml}"
SFT_ROOT="${SFT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosi-qwen1.5b}"
RUN_ROOT="${RUN_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosi-qwen1.5b-reward-ablation}"
SEED="${SEED:-42}"
MODE_ORDER="${MODE_ORDER:-6 2 3}"
ABLATIONS="${ABLATIONS:-no_sentiment no_similarity}"

mkdir -p "$RUN_ROOT"

for mode in $MODE_ORDER; do
    sft_mode_dir="$SFT_ROOT/mode${mode}"
    best_ckpt="$(find "$sft_mode_dir" -type f -name checkpoint_best.pth -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"

    if [[ -z "$best_ckpt" ]]; then
        echo "No checkpoint_best.pth found under $sft_mode_dir" >&2
        exit 1
    fi

    for ablation in $ABLATIONS; do
        case "$ablation" in
            no_sentiment)
                reward_options=(run.grpo_use_sentiment_reward=false)
                ;;
            no_similarity)
                reward_options=(run.grpo_use_similarity_reward=false)
                ;;
            no_format)
                reward_options=(run.grpo_use_format_reward=false)
                ;;
            no_length)
                reward_options=(run.grpo_use_length_reward=false)
                ;;
            *)
                echo "Unknown ablation: $ablation" >&2
                exit 1
                ;;
        esac

        output_dir="$RUN_ROOT/$ablation/mode${mode}"
        log_file="$RUN_ROOT/$ablation/mode${mode}.log"
        mkdir -p "$output_dir"

        echo "===== MOSI mode${mode} reward ablation: $ablation ====="
        echo "SFT checkpoint: $best_ckpt"
        echo "Seed:           $SEED"
        echo "Output:         $output_dir"

        CUDA_VISIBLE_DEVICES="$GPU_ID" python train.py \
            --cfg-path "$CFG_PATH" \
            --options \
            datasets.mosi_imagination.build_info.missing_mode="$mode" \
            run.resume_ckpt_path="$best_ckpt" \
            run.resume_reset_epoch=true \
            run.seed="$SEED" \
            run.output_dir="$output_dir" \
            "${reward_options[@]}" \
            2>&1 | tee "$log_file"
    done
done
