#!/usr/bin/env bash
set -Eeuo pipefail

# 三数据集统一的 m6（仅文本可见）语义融合验证入口。
# Oracle 为可选项，因为目前只有 MOSI 已构造无标签真实模态描述映射。
: "${DATASET:?必须指定 DATASET}"
: "${TRAIN_JSON:?必须指定 TRAIN_JSON}"
: "${VALID_JSON:?必须指定 VALID_JSON}"
: "${TGRF_MAP:?必须指定 TGRF_MAP}"

REPO=/home/zy/mywork/Emotion-LLaMA-mainqwen
CKPT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints
SEEDS="${SEEDS:-42,111,1111}"
OUT="${OUT:-$CKPT/sphf_m6_three_datasets/$DATASET-seeds-${SEEDS//,/-}}"
mkdir -p "$OUT"

ORACLE_ARGS=()
if [[ -n "${ORACLE_MAP:-}" ]]; then
  ORACLE_ARGS=(--oracle-map "$ORACLE_MAP")
fi

CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" PYTHONNOUSERSITE=1 \
  /home/zy/anaconda3/envs/qwensth/bin/python "$REPO/scripts/run_mosi_sphf_pilot.py" \
  --train-json "$TRAIN_JSON" --valid-json "$VALID_JSON" \
  --tgrf-map "$TGRF_MAP" "${ORACLE_ARGS[@]}" \
  --text-model /home/zy/mywork/pretrainedModels/multilingual-e5-base \
  --output-dir "$OUT" --device cuda --seeds "$SEEDS" \
  2>&1 | tee "$OUT/run.log"
