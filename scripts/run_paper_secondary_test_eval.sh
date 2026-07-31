#!/usr/bin/env bash
set -Eeuo pipefail

# Resumable test evaluation for existing MOSI mechanism checkpoints.
# No training is performed. The validation-best checkpoint is loaded and
# evaluated on the official test split.
#
# Default jobs:
#   reward ablations: no_sentiment/no_similarity/no_format/no_length, m2/m3/m6
#   optimizer controls: standard-GRPO/ref-GRPO/SDPO-v2, m0/m2/m3/m6
# Optional after training:
#   METHODS="no_sft_anchor" (m2/m3/m6)
#
# Usage on the server:
#   GPU_ID=3 bash scripts/run_paper_secondary_test_eval.sh
#
# Useful overrides:
#   METHODS="reward_no_sentiment standard_grpo"
#   MODES="2 3 6"        # overrides each method's default modes
#   DRY_RUN=1             # only verify paths and print jobs
#   SKIP_EXISTING=1       # resume without repeating completed jobs

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-3}"

METHODS="${METHODS:-reward_no_sentiment reward_no_similarity reward_no_format reward_no_length standard_grpo ref_grpo sdpo}"
MODES="${MODES:-}"
EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/paper_secondary_test_eval}"
LOG_ROOT="${LOG_ROOT:-$EVAL_ROOT/_controller_logs}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MIN_FREE_MB="${MIN_FREE_MB:-8000}"
ALLOW_LOW_MEMORY="${ALLOW_LOW_MEMORY:-0}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$EVAL_ROOT" "$LOG_ROOT"

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
info() { echo "[$(timestamp)] [INFO] $*"; }
error() { echo "[$(timestamp)] [ERROR] $*" >&2; }

on_error() {
  local exit_code=$?
  error "Evaluation stopped (exit code: $exit_code)."
  error "Fix the first error and rerun the same command; completed jobs are skipped."
  exit "$exit_code"
}
trap on_error ERR

require_path() {
  local path="$1" label="$2"
  if [[ ! -e "$path" ]]; then
    error "$label does not exist: $path"
    exit 1
  fi
}

check_gpu_memory() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    info "nvidia-smi unavailable; skipping GPU-memory preflight."
    return
  fi
  local free_mb
  free_mb="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
    | sed -n "$((GPU_ID + 1))p" | tr -d '[:space:]')"
  if [[ -z "$free_mb" ]]; then
    error "Cannot read memory for GPU $GPU_ID."
    exit 1
  fi
  info "GPU $GPU_ID free memory: ${free_mb} MiB (required: ${MIN_FREE_MB} MiB)."
  if (( free_mb < MIN_FREE_MB )) && [[ "$ALLOW_LOW_MEMORY" != "1" ]]; then
    error "GPU $GPU_ID has insufficient free memory."
    exit 1
  fi
}

resolve_job() {
  local method="$1"
  case "$method" in
    reward_no_sentiment|reward_no_similarity|reward_no_format|reward_no_length)
      local variant="${method#reward_}"
      JOB_ENTRY="$PROJECT_ROOT/train.py"
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosi_grpo.yaml"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-reward-ablation/$variant"
      JOB_DEFAULT_MODES="2 3 6"
      ;;
    standard_grpo)
      JOB_ENTRY="$PROJECT_ROOT/train_standard_grpo.py"
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosi_standard_grpo.yaml"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-standard-grpo-v2"
      JOB_DEFAULT_MODES="0 2 3 6"
      ;;
    ref_grpo)
      JOB_ENTRY="$PROJECT_ROOT/train_ref_grpo.py"
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosi_ref_grpo.yaml"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-ref-grpo-v2"
      JOB_DEFAULT_MODES="0 2 3 6"
      ;;
    sdpo)
      JOB_ENTRY="$PROJECT_ROOT/train_sdpo.py"
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosi_sdpo.yaml"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-sdpo-v2"
      JOB_DEFAULT_MODES="0 2 3 6"
      ;;
    no_sft_anchor)
      JOB_ENTRY="$PROJECT_ROOT/train.py"
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosi_grpo.yaml"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-no-sft-anchor"
      JOB_DEFAULT_MODES="2 3 6"
      ;;
    *)
      error "Unsupported method: $method"
      exit 1
      ;;
  esac
  require_path "$JOB_ENTRY" "Evaluation entry point"
  require_path "$JOB_CFG" "Config"
  require_path "$JOB_CKPT_ROOT" "Checkpoint root"
}

select_best_checkpoint() {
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
    best_metric = float("-inf")
    if os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
            for raw_line in handle:
                try:
                    row = json.loads(raw_line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                value = row.get("valid_agg_metrics", row.get("valid_Corr"))
                if value is not None:
                    try:
                        best_metric = max(best_metric, float(value))
                    except (TypeError, ValueError):
                        pass
    ranked.append((best_metric, os.path.getmtime(checkpoint), checkpoint))

ranked.sort(reverse=True)
print(ranked[0][2])
PY
}

job_is_complete() {
  local controller_log="$1"
  [[ -f "$controller_log" ]] && rg -q '\[test\].*Results:.*Corr' "$controller_log"
}

run_one() {
  local method="$1" mode="$2"
  local checkpoint output_dir controller_log

  resolve_job "$method"
  if ! checkpoint="$(select_best_checkpoint "$JOB_CKPT_ROOT/mode${mode}")"; then
    error "No validation-selected checkpoint under $JOB_CKPT_ROOT/mode${mode}"
    exit 1
  fi

  output_dir="$EVAL_ROOT/mosi/$method/mode${mode}"
  controller_log="$LOG_ROOT/mosi_${method}_mode${mode}.log"
  mkdir -p "$output_dir"

  if [[ "$SKIP_EXISTING" == "1" ]] && job_is_complete "$controller_log"; then
    info "SKIP completed: mosi / $method / mode${mode}"
    return
  fi

  info "START: mosi / $method / mode${mode}"
  info "Checkpoint: $checkpoint"
  info "Entry:      $JOB_ENTRY"
  info "Output:     $output_dir"

  if [[ "$DRY_RUN" == "1" ]]; then
    return
  fi

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
      "$PYTHON_BIN" "$JOB_ENTRY" \
      --cfg-path "$JOB_CFG" \
      --options \
      model.ckpt="$checkpoint" \
      model.use_grad_checkpoint=False \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      'datasets.mosi_imagination.build_info.splits=[train,test]' \
      run.evaluate=True \
      run.max_epoch=1 \
      run.train_splits=[] \
      run.valid_splits=[] \
      'run.test_splits=["test"]' \
      run.distributed=False \
      run.wandb_log=False \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$controller_log"

  if ! job_is_complete "$controller_log"; then
    error "Command exited but no test metrics were found: $method / mode${mode}"
    exit 1
  fi
  info "DONE: mosi / $method / mode${mode}"
}

write_summary() {
  EVAL_ROOT="$EVAL_ROOT" "$PYTHON_BIN" - <<'PY'
import ast
import csv
import glob
import os
import re

root = os.environ["EVAL_ROOT"]
name_re = re.compile(r"^mosi_(.+)_mode([0-6])\.log$")
result_re = re.compile(r"\[test\]\s+Epoch\s+.*?\s+Results:\s*(\{.*\})\s*$")
records = []

for log_path in glob.glob(os.path.join(root, "_controller_logs", "mosi_*_mode*.log")):
    match = name_re.match(os.path.basename(log_path))
    if not match:
        continue
    row = None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            result = result_re.search(line)
            if not result:
                continue
            try:
                candidate = ast.literal_eval(result.group(1))
            except (SyntaxError, ValueError):
                continue
            if isinstance(candidate, dict) and "Corr" in candidate:
                row = candidate
    if row is not None:
        method, mode = match.groups()
        records.append((method, int(mode), log_path, row))

fields = [
    "dataset", "method", "mode", "MAE", "Corr", "Non0_Acc2", "Non0_F1",
    "Has0_Acc2", "Has0_F1", "Mult_acc_5", "Mult_Acc7", "BLEU", "ROUGE",
    "BERTScore", "log_path",
]
path = os.path.join(root, "test_metrics.tsv")
with open(path, "w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    for method, mode, log_path, row in sorted(records):
        writer.writerow({
            "dataset": "mosi",
            "method": method,
            "mode": mode,
            **{key: row.get(key) for key in fields[3:-1]},
            "log_path": log_path,
        })
print(path)
PY
}

main() {
  require_path "$CKPT_ROOT" "Checkpoint root"
  require_path "$PYTHON_BIN" "Python interpreter"
  check_gpu_memory

  local method mode modes_for_method
  for method in $METHODS; do
    resolve_job "$method"
    modes_for_method="${MODES:-$JOB_DEFAULT_MODES}"
    for mode in $modes_for_method; do
      run_one "$method" "$mode"
    done
  done

  if [[ "$DRY_RUN" != "1" ]]; then
    local summary_path
    summary_path="$(write_summary)"
    info "All requested evaluations completed. Summary: $summary_path"
  else
    info "Dry run completed; no model was loaded."
  fi
}

main "$@"
