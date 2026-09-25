#!/usr/bin/env bash
set -Eeuo pipefail

# 文本目标依赖完整离线标注；启动前严格校验三个 split，
# 防止中途回退到原台词或在不完整标注上训练。
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  for candidate in \
    /home/zy/anaconda3/envs/qwensth/bin/python \
    /mnt/disk1/zy/miniconda3/envs/qwensth/bin/python; do
    [[ -x "$candidate" ]] && PYTHON_BIN="$candidate" && break
  done
fi
: "${PYTHON_BIN:?未找到 qwensth Python，请显式设置 PYTHON_BIN}"
GPU_ID="${GPU_ID:-0}"
MODE="${MODE:?MODE must be one of 1, 4, 5}"
case "$MODE" in 1|4|5) ;; *) echo "MODE 必须为 1/4/5" >&2; exit 2;; esac

ANN_ROOT="${ANN_ROOT:-/home/zy/mywork/cmumosi-process/text_semantic_annotations/deepseek-v4-flash-0731-v3-concise}"
"$PYTHON_BIN" - "$ANN_ROOT" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
expected = {"train": 1284, "valid": 229, "test": 686}
for split, count in expected.items():
    path = root / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    ids = {str(row.get("sample_id", "")) for row in rows if row.get("text_description")}
    if len(rows) != count or len(ids) != count:
        raise SystemExit(f"{split} 标注不完整: rows={len(rows)} unique_valid={len(ids)} expected={count}")
print("文本语义标注完整性检查通过")
PY

OUTPUT_BASE="${OUTPUT_BASE:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/save_checkpoint-mosi-qwen1.5b-spi-temporal-textdesc}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHON_BIN
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
cd "$PROJECT_ROOT"
exec "$PYTHON_BIN" train.py \
  --cfg-path train_configs/qwenmosi_spi_temporal_mean_formal.yaml \
  --options \
    datasets.mosi_imagination.build_info.missing_mode="$MODE" \
    run.output_dir="$OUTPUT_BASE/mode$MODE" \
    run.job_name="mosi_spi_temporal_textdesc_m$MODE"
