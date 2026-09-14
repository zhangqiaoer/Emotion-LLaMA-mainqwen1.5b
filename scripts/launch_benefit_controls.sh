#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
ROOT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/mosi_absolute_benefit_0914
TOKENS="${TOKENS:?}"
SUFFIX=""
if [[ "$TOKENS" == 256 ]]; then SUFFIX=_tokens256; fi
# 等待已有评测产物，最多两小时；不启动重复生成或覆盖旧结果。
ready=0
for attempt in $(seq 1 240); do
  ready=1
  for method in sft relative absolute; do
    if [[ ! -f "$ROOT/full_eval_${method}${SUFFIX}/DONE" ]]; then ready=0; fi
  done
  if [[ "$ready" == 1 ]]; then break; fi
  sleep 30
done
[[ "$ready" == 1 ]] || { echo '评测依赖未完成，退出'; exit 2; }
OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 /home/zy/anaconda3/envs/qwensth/bin/python -u \
 scripts/audit_benefit_controls.py --root "$ROOT" --tokens "$TOKENS"
