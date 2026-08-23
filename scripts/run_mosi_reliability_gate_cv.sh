#!/usr/bin/env bash
# MOSI m2/m3/m6 可靠性门控可行性试验。
# 本脚本只读取已经冻结的 validation 逐样本预测，不启动大模型训练，也不读取 test。
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
OUTPUT_DIR="${OUTPUT_DIR:-$CKPT_ROOT/mosi_reliability_gate_cv_pilot}"
PYTHON_BIN="${PYTHON_BIN:-python}"
BOOTSTRAP="${BOOTSTRAP:-10000}"
SEED="${SEED:-42}"

MODE2_INPUT="${MODE2_INPUT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-imagination-description-probe/mode2/20260811144250/result/sample_results_valid_epoch11_20260811144250.jsonl}"
MODE3_INPUT="${MODE3_INPUT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-imagination-description-probe/mode3/20260811144250/result/sample_results_valid_epoch9_20260811144250.jsonl}"
MODE6_INPUT="${MODE6_INPUT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-imagination-description-probe/mode6/20260811144250/result/sample_results_valid_epoch10_20260811144250.jsonl}"

for input_path in "$MODE2_INPUT" "$MODE3_INPUT" "$MODE6_INPUT"; do
  [[ -f "$input_path" ]] || {
    echo "[ERROR] 缺少逐样本输入：$input_path" >&2
    exit 1
  }
done

if [[ -e "$OUTPUT_DIR/summary.tsv" && "${OVERWRITE:-0}" != "1" ]]; then
  echo "[ERROR] 输出已存在：$OUTPUT_DIR/summary.tsv" >&2
  echo "[ERROR] 如需确定性重跑，请设置 OVERWRITE=1 或更换 OUTPUT_DIR。" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
cd "$PROJECT_ROOT"

"$PYTHON_BIN" scripts/analyze_reliability_gate_cv.py \
  --input "2=$MODE2_INPUT" \
  --input "3=$MODE3_INPUT" \
  --input "6=$MODE6_INPUT" \
  --output-dir "$OUTPUT_DIR" \
  --folds 5 \
  --inner-folds 4 \
  --seed "$SEED" \
  --margin 0.05 \
  --bootstrap "$BOOTSTRAP"

echo "[INFO] 可靠性门控结果：$OUTPUT_DIR/summary.tsv"
echo "[INFO] 配对 bootstrap：$OUTPUT_DIR/paired_bootstrap.tsv"
