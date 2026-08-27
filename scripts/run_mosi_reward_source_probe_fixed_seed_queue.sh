#!/usr/bin/env bash
set -Eeuo pipefail

# 修复随机种子后的描述探针正式重跑队列。
# 每张 GPU 串行执行 METHOD_ORDER，避免同卡并发加载 Qwen 引发显存竞争；
# 输出统一写入 seed${SEED}-fixed 隔离目录，不覆盖旧的无效多 seed 结果。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
GPU_ID="${GPU_ID:?必须指定 GPU_ID}"
SEED="${SEED:?必须指定 SEED}"
METHOD_ORDER="${METHOD_ORDER:-tgrf}"
# 后台启动时可用逗号传递多方法，避免远程 shell 对带空格环境变量的二次解析。
METHOD_ORDER="${METHOD_ORDER//,/ }"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
RUN_TAG="${RUN_TAG:-seed${SEED}-fixed}"
MAX_EPOCH="${MAX_EPOCH:-12}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

for method in $METHOD_ORDER; do
  echo "[$(date '+%F %T')] GPU${GPU_ID} 开始 ${method} seed=${SEED} modes=${MODE_ORDER}"
  PROJECT_ROOT="$PROJECT_ROOT" \
  METHOD="$method" GPU_ID="$GPU_ID" MODE_ORDER="$MODE_ORDER" \
  PHASE=train SEED="$SEED" RUN_TAG="$RUN_TAG" \
  MAX_EPOCH="$MAX_EPOCH" SKIP_EXISTING="$SKIP_EXISTING" DRY_RUN="$DRY_RUN" \
  bash "$PROJECT_ROOT/scripts/run_mosi_reward_source_probe.sh"
done

echo "[$(date '+%F %T')] GPU${GPU_ID} 队列完成：${METHOD_ORDER} / seed=${SEED}"
