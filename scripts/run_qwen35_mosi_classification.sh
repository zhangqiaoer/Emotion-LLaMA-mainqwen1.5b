#!/usr/bin/env bash
# 中文说明：下载完成后先做烟雾验证，验证成功才并行启动三种缺失模式。
set -euo pipefail
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
PY=/home/zy/anaconda3/envs/qwensth/bin/python
TMUX=/mnt/disk1/zy/anaconda3/bin/tmux
MODEL=/home/zy/mywork/pretrainedModels/Qwen3.5-2B
ROOT=/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/qwen35-mosi-classification
mkdir -p "$ROOT"
while [[ ! -f "$MODEL/DOWNLOAD_COMPLETED" ]]; do
  if ! "$TMUX" has-session -t download_qwen35_2b 2>/dev/null; then
    echo '下载进程已退出但未完成，请检查 download_qwen35_2b.log'; exit 1
  fi
  sleep 30
done
CUDA_VISIBLE_DEVICES=1 "$PY" train_qwen35_mosi_classification.py --mode 3 --smoke --output "$ROOT/smoke-m3" > "$ROOT/smoke-m3.log" 2>&1
# 只有前向、反向和验证全链路成功，才会启动正常训练。
for MODE in 2 3 6; do
  case "$MODE" in 2) GPU=1;; 3) GPU=2;; 6) GPU=3;; esac
  NAME="qwen35_cls_m${MODE}"
  "$TMUX" new-session -d -s "$NAME" "cd /home/zy/mywork/Emotion-LLaMA-mainqwen && CUDA_VISIBLE_DEVICES=$GPU $PY train_qwen35_mosi_classification.py --mode $MODE --output $ROOT/mode$MODE > $ROOT/mode$MODE.log 2>&1"
done
echo '三种缺失模式正式训练均已提交至独立 tmux。'
