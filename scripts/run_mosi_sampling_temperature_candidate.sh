#!/usr/bin/env bash
# 在 MOSI m2 上生成一个指定温度与随机种子的描述候选，用于定位稳定解码与有效多样性的边界。
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$CKPT_ROOT/mosi_sampling_temperature_sweep}"
GPU_ID="${GPU_ID:?必须设置 GPU_ID}"
TEMPERATURE="${TEMPERATURE:?必须设置 TEMPERATURE}"
SEED="${SEED:?必须设置 SEED}"
TOP_P="${TOP_P:-1.0}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.10}"
MIN_FREE_MB="${MIN_FREE_MB:-8000}"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

free_mb="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | head -n1 | tr -d ' ')"
[[ "$free_mb" =~ ^[0-9]+$ ]] || fail "无法读取 GPU$GPU_ID 空闲显存"
(( free_mb >= MIN_FREE_MB )) || fail "GPU$GPU_ID 空闲显存 ${free_mb}MB，小于 ${MIN_FREE_MB}MB"

TGRF_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-tgrf-mtl"
tgrf_checkpoint="$(find "$TGRF_ROOT/mode2" -mindepth 2 -maxdepth 2 -type f \
  -name checkpoint_best.pth -print0 | xargs -0 -r ls -t | head -n1)"
[[ -f "$tgrf_checkpoint" ]] || fail "找不到 MOSI m2 TGRF-MTL best checkpoint"

temperature_tag="${TEMPERATURE/./p}"
job_root="$OUTPUT_ROOT/temp${temperature_tag}_seed${SEED}"
if [[ -f "$job_root/.done" ]]; then
  info "结果已存在，跳过：$job_root"
  exit 0
fi
mkdir -p "$job_root"

info "启动 MOSI m2 解码边界实验：temperature=$TEMPERATURE top_p=$TOP_P seed=$SEED"
cd "$PROJECT_ROOT"
CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 "$PYTHON_BIN" train.py \
  --cfg-path "$CFG_PATH" \
  --options \
  model.ckpt="$tgrf_checkpoint" \
  model.use_grad_checkpoint=False \
  model.gated_training_stage=direct_warmup \
  model.gated_imagination_control=normal \
  datasets.mosi_imagination.build_info.missing_mode=2 \
  datasets.mosi_imagination.build_info.include_sentiment_in_answer=False \
  datasets.mosi_imagination.build_info.external_description_path= \
  run.evaluate=True run.max_epoch=1 \
  run.train_splits=[] run.valid_splits=[] \
  'run.test_splits=["valid"]' \
  run.distributed=False run.wandb_log=False \
  run.seed="$SEED" \
  run.val_do_sample=True run.val_top_p="$TOP_P" \
  run.val_temperature="$TEMPERATURE" \
  run.val_repetition_penalty="$REPETITION_PENALTY" \
  run.output_dir="$job_root" \
  >"$job_root/run.log" 2>&1

result_file="$(find "$job_root" -type f -name 'sample_results_valid_*.jsonl' \
  -print0 | xargs -0 -r ls -t | head -n1)"
[[ -f "$result_file" ]] || fail "未找到 validation 生成结果：$job_root"
touch "$job_root/.done"
info "完成：$job_root"
