#!/usr/bin/env bash
set -Eeuo pipefail
# 独立输出目录；冒烟失败立即停止，不把未完成的实验当成正式训练。
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
ROOT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints
BASE="$ROOT/mosi_absolute_benefit_0914"
TAG="${TAG:-trainmode_fix}"
MODE="${MODE:?必须指定relative或absolute}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:?必须指定GPU}"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
PY=/home/zy/anaconda3/envs/qwensth/bin/python
ARGS=(--mode "$MODE" --source "$BASE/scorer_seed42"
 --scorer "$BASE/gate_fast_seed42/learned.pth"
 --sft "$ROOT/mosi_generation_multiseed/seed111/sft/mode6/20260902153026/checkpoint_best.pth")
"$PY" -u scripts/run_mosi_benefit_policy.py "${ARGS[@]}" --steps 1 --eval-limit 2 --output "$BASE/policy_${MODE}_${TAG}_smoke"
test -f "$BASE/policy_${MODE}_${TAG}_smoke/DONE"
"$PY" -u scripts/run_mosi_benefit_policy.py "${ARGS[@]}" --steps 100 --eval-limit 64 --output "$BASE/policy_${MODE}_${TAG}_100steps"
