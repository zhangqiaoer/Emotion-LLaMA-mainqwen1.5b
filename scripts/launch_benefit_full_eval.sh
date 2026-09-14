#!/usr/bin/env bash
set -Eeuo pipefail
# 固定原解码设置，补全内部校准集，不重训、不使用官方valid/test。
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
ROOT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints
BASE="$ROOT/mosi_absolute_benefit_0914"
export CUDA_VISIBLE_DEVICES="${GPU_ID:?}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
PY=/home/zy/anaconda3/envs/qwensth/bin/python
MAX_TOKENS="${MAX_TOKENS:-160}"
# 非默认长度使用独立目录，保留原160-token结果用于配对比较。
SUFFIX=""
if [[ "$MAX_TOKENS" != 160 ]]; then SUFFIX="_tokens${MAX_TOKENS}"; fi
for condition in ${CONDITIONS:?}; do
  EXTRA=()
  if [[ "$condition" != sft ]]; then
    EXTRA=(--policy-checkpoint "$BASE/policy_${condition}_trainmode_fix_100steps/policy_final.pth")
  fi
  "$PY" -u scripts/run_mosi_benefit_policy.py --eval-only --eval-limit 259 --mode relative \
    --sft "$ROOT/mosi_generation_multiseed/seed111/sft/mode6/20260902153026/checkpoint_best.pth" \
    --source "$BASE/scorer_seed42" --scorer "$BASE/gate_fast_seed42/learned.pth" \
    --eval-max-new-tokens "$MAX_TOKENS" \
    --output "$BASE/full_eval_${condition}${SUFFIX}" "${EXTRA[@]}"
done
