#!/usr/bin/env bash
set -uo pipefail
# 在单张卡上串行覆盖多个缺失模式；某一模式验收失败也继续后续模式。
: "${GPU_ID:?must set GPU_ID}"
: "${MODE_ORDER:?must set MODE_ORDER}"
: "${RUN_ROOT:?must set RUN_ROOT}"

launcher=/home/zy/mywork/Emotion-LLaMA-mainqwen/scripts/run_meld_single_sft.sh
failed=()
for mode in $MODE_ORDER; do
  if ! GPU_ID="$GPU_ID" MODE_ORDER="$mode" RUN_ROOT="$RUN_ROOT" \
      bash "$launcher"; then
    failed+=("$mode")
    # 保留失败现场和日志，不删除、不覆盖，便于逐模式定位。
    touch "$RUN_ROOT/mode${mode}/FAILED"
  fi
done

if ((${#failed[@]})); then
  echo "MELD modes failed validation: ${failed[*]}" >&2
  exit 1
fi
echo "MELD modes completed: $MODE_ORDER"
