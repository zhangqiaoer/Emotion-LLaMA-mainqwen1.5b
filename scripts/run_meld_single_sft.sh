#!/usr/bin/env bash
set -Eeuo pipefail
# 单句SPI-SFT；每个模式独立checkpoint，正式运行禁止覆盖已有实验目录。
ROOT=/home/zy/mywork/Emotion-LLaMA-mainqwen
PY=/home/zy/anaconda3/envs/qwensth/bin/python
: "${RUN_ROOT:?必须提供独立RUN_ROOT}"
: "${GPU_ID:=2}" "${MODE_ORDER:=2 3}" "${SMOKE:=0}"
: "${SMOKE_ITERS:=2}" "${SMOKE_TRAIN_LIMIT:=8}" "${SMOKE_VALID_LIMIT:=4}"
: "${MIN_VALID_RATE:=0.50}"
export CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$ROOT"
mkdir -p "$RUN_ROOT"
for mode in $MODE_ORDER; do
  out="$RUN_ROOT/mode${mode}"
  [[ ! -e "$out" ]] || { echo "输出已存在，禁止覆盖: $out"; exit 1; }
  mkdir -p "$out"
  git rev-parse HEAD > "$out/code_commit.txt"
  cp /home/zy/mywork/MELD/single_sft_v1/audit.json "$out/data_audit.json"
  extra=()
  if [[ "$SMOKE" == 1 ]]; then
    extra=(run.max_epoch=1 run.iters_per_epoch="$SMOKE_ITERS" run.num_workers=0
      datasets.meld_single.build_info.train_limit="$SMOKE_TRAIN_LIMIT"
      datasets.meld_single.build_info.valid_limit="$SMOKE_VALID_LIMIT")
  fi
  "$PY" train_meld_single.py --cfg-path train_configs/qwenmeld_single_sft.yaml --options \
    datasets.meld_single.build_info.missing_mode="$mode" run.output_dir="$out" "${extra[@]}" \
    2>&1 | tee "$out/launch.log"
  # 完成必须同时存在checkpoint与逐样本验证输出，不能只看进程退出。
  [[ -n "$(find "$out" -name checkpoint_best.pth -print -quit)" ]]
  [[ -n "$(find "$out" -name 'sample_results_valid_epoch*.jsonl' -print -quit)" ]]
  # 进程正常退出不代表分类链路正确；至少要真正生成可解析的情绪字段。
  "$PY" scripts/check_meld_generation.py --run-dir "$out" \
    --min-valid-rate "$MIN_VALID_RATE"
  touch "$out/COMPLETED"
done
