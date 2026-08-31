#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI sentence-embedding semantic reward 对照实验。
# 除了把历史 token Jaccard 替换为冻结 multilingual-E5 cosine 外，
# SFT 初始化、K=4、组合奖励权重、训练轮数与正式 TGRF 保持一致。
# 默认在 CPU 上运行 E5，避免与 Qwen 争用显存；需要时可显式改为 cuda。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-0}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_grpo.yaml}"
SFT_ROOT="${SFT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b}"
RUN_ROOT="${RUN_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-sentence-cosine}"
E5_MODEL="${E5_MODEL:-/home/zy/mywork/pretrainedModels/multilingual-e5-base}"
SENTENCE_DEVICE="${SENTENCE_DEVICE:-cpu}"
SENTENCE_BATCH_SIZE="${SENTENCE_BATCH_SIZE:-32}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

[[ -f "$CFG_PATH" ]] || fail "缺少训练配置：$CFG_PATH"
[[ -f "$E5_MODEL/config.json" ]] || fail "E5 模型尚未完整下载：$E5_MODEL"
[[ -f "$E5_MODEL/tokenizer_config.json" ]] || fail "E5 tokenizer 不完整：$E5_MODEL"
mkdir -p "$RUN_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

select_sft_checkpoint() {
  local mode_dir="$1"
  "$PYTHON_BIN" - "$mode_dir" <<'PY'
import glob
import json
import os
import sys

mode_dir = sys.argv[1]
candidates = glob.glob(os.path.join(mode_dir, "20*", "checkpoint_best.pth"))
if not candidates:
    raise SystemExit(2)

ranked = []
for checkpoint in candidates:
    log_path = os.path.join(os.path.dirname(checkpoint), "log.txt")
    best = float("-inf")
    if os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                value = row.get("valid_agg_metrics", row.get("valid_Corr")) if isinstance(row, dict) else None
                if value is not None:
                    try:
                        best = max(best, float(value))
                    except (TypeError, ValueError):
                        pass
    ranked.append((best, os.path.getmtime(checkpoint), checkpoint))

ranked.sort(reverse=True)
print(ranked[0][2])
PY
}

for mode in $MODE_ORDER; do
  output_dir="$RUN_ROOT/mode${mode}"
  if [[ "$SKIP_EXISTING" == "1" ]] \
    && find "$output_dir" -type f -name checkpoint_best.pth -print -quit 2>/dev/null | grep -q .; then
    echo "[SKIP] 已存在 sentence-cosine checkpoint：mode${mode}"
    continue
  fi

  if ! sft_ckpt="$(select_sft_checkpoint "$SFT_ROOT/mode${mode}")"; then
    fail "找不到 mode${mode} 的 SFT 初始化 checkpoint：$SFT_ROOT/mode${mode}"
  fi

  mkdir -p "$output_dir"
  echo "===== MOSI TGRF sentence cosine: mode${mode} ====="
  echo "SFT checkpoint: $sft_ckpt"
  echo "E5 model:      $E5_MODEL"
  echo "E5 device:     $SENTENCE_DEVICE"
  echo "Output:        $output_dir"

  if [[ "$DRY_RUN" == "1" ]]; then
    continue
  fi

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
      "$PYTHON_BIN" train.py \
      --cfg-path "$CFG_PATH" \
      --options \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      run.resume_ckpt_path="$sft_ckpt" \
      run.resume_reset_epoch=true \
      run.grpo_similarity_backend=sentence_cosine \
      run.grpo_sentence_embedding_model="$E5_MODEL" \
      run.grpo_sentence_embedding_device="$SENTENCE_DEVICE" \
      run.grpo_sentence_embedding_batch_size="$SENTENCE_BATCH_SIZE" \
      run.grpo_similarity_scale=0.2 \
      run.grpo_sft_coef=0.05 \
      run.seed="$SEED" \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$RUN_ROOT/mode${mode}.log"
done

echo "全部 MOSI sentence-cosine 任务完成。"
