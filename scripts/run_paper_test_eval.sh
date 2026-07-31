#!/usr/bin/env bash
set -Eeuo pipefail

# Sequential, resumable test evaluation for the paper's main 3 x 3 x 7 matrix:
#   datasets: MOSI / SIMS / MOSEI
#   methods:  Direct / SPI-SFT / TGRF
#   modes:    m0 ... m6
#
# Typical usage:
#   GPU_ID=3 bash scripts/run_paper_test_eval.sh
#
# Useful overrides:
#   DATASETS="mosi sims" METHODS="direct spi_sft tgrf" MODES="0 1 2 3 4 5 6"
#   SKIP_EXISTING=1 MIN_FREE_MB=8000 DRY_RUN=0

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-3}"

DATASETS="${DATASETS:-mosi sims mosei}"
METHODS="${METHODS:-direct spi_sft tgrf}"
MODES="${MODES:-0 1 2 3 4 5 6}"

EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/paper_test_eval}"
LOG_ROOT="${LOG_ROOT:-$EVAL_ROOT/_controller_logs}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MIN_FREE_MB="${MIN_FREE_MB:-8000}"
ALLOW_LOW_MEMORY="${ALLOW_LOW_MEMORY:-0}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$EVAL_ROOT" "$LOG_ROOT"

timestamp() {
  date '+%Y-%m-%d %H:%M:%S'
}

info() {
  echo "[$(timestamp)] [INFO] $*"
}

error() {
  echo "[$(timestamp)] [ERROR] $*" >&2
}

on_error() {
  local exit_code=$?
  error "Evaluation stopped (exit code: $exit_code)."
  error "Re-run the same command after fixing the error; completed jobs will be skipped."
  exit "$exit_code"
}
trap on_error ERR

require_path() {
  local path="$1"
  local label="$2"
  if [[ ! -e "$path" ]]; then
    error "$label does not exist: $path"
    exit 1
  fi
}

check_gpu_memory() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    info "nvidia-smi is unavailable; skipping GPU-memory preflight."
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
    error "Choose another GPU, wait for current jobs, or explicitly set ALLOW_LOW_MEMORY=1."
    exit 1
  fi
}

resolve_mosei_tgrf_root() {
  local path
  path="$(find "$CKPT_ROOT" -maxdepth 1 -type d \
    -name 'save_checkpoint-mosei-qwen1.5b-grpo-full*' -print -quit)"
  if [[ -z "$path" ]]; then
    error "Cannot locate the MOSEI TGRF-full checkpoint directory."
    exit 1
  fi
  printf '%s\n' "$path"
}

resolve_job() {
  local dataset="$1"
  local method="$2"

  case "$dataset:$method" in
    mosi:direct)
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosi_direct.yaml"
      JOB_DATASET_KEY="datasets.mosi_direct_sentiment"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-direct"
      ;;
    mosi:spi_sft)
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosi.yaml"
      JOB_DATASET_KEY="datasets.mosi_imagination"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b"
      ;;
    mosi:tgrf)
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosi.yaml"
      JOB_DATASET_KEY="datasets.mosi_imagination"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-v2grpo"
      ;;
    sims:direct)
      JOB_CFG="$PROJECT_ROOT/train_configs/qwensims_direct.yaml"
      JOB_DATASET_KEY="datasets.sims_direct_sentiment"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-sims-qwen1.5b-direct"
      ;;
    sims:spi_sft)
      JOB_CFG="$PROJECT_ROOT/train_configs/qwensims.yaml"
      JOB_DATASET_KEY="datasets.sims_imagination"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-sims-qwen1.5b-formatfix"
      ;;
    sims:tgrf)
      JOB_CFG="$PROJECT_ROOT/train_configs/qwensims.yaml"
      JOB_DATASET_KEY="datasets.sims_imagination"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-sims-qwen1.5b-grpo"
      ;;
    mosei:direct)
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosei_direct.yaml"
      JOB_DATASET_KEY="datasets.mosi_direct_sentiment"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosei-qwen1.5b-direct-full"
      ;;
    mosei:spi_sft)
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosei.yaml"
      JOB_DATASET_KEY="datasets.mosi_imagination"
      JOB_CKPT_ROOT="$CKPT_ROOT/save_checkpoint-mosei-qwen1.5b-full"
      ;;
    mosei:tgrf)
      JOB_CFG="$PROJECT_ROOT/train_configs/qwenmosei.yaml"
      JOB_DATASET_KEY="datasets.mosi_imagination"
      JOB_CKPT_ROOT="$(resolve_mosei_tgrf_root)"
      ;;
    *)
      error "Unsupported dataset/method combination: $dataset / $method"
      exit 1
      ;;
  esac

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
  local output_dir="$1"
  local controller_log="$2"
  local log_path

  while IFS= read -r log_path; do
    if rg -q '"test_Corr"' "$log_path"; then
      return 0
    fi
  done < <(find "$output_dir" -type f -name log.txt -print 2>/dev/null || true)

  # The current RunnerBase prints test metrics but does not call log_stats() for
  # test splits, so successful results may exist only in the controller log.
  if [[ -f "$controller_log" ]] \
    && rg -q '\[test\].*Results:.*Corr' "$controller_log"; then
    return 0
  fi

  return 1
}

run_one() {
  local dataset="$1"
  local method="$2"
  local mode="$3"
  local mode_dir checkpoint output_dir controller_log

  resolve_job "$dataset" "$method"
  mode_dir="$JOB_CKPT_ROOT/mode${mode}"
  require_path "$mode_dir" "Mode checkpoint directory"

  if ! checkpoint="$(select_best_checkpoint "$mode_dir")"; then
    error "No usable checkpoint_best.pth under: $mode_dir"
    error "For SIMS Direct, complete modes 1/4/5 before starting the full test matrix."
    exit 1
  fi

  output_dir="$EVAL_ROOT/$dataset/$method/mode${mode}"
  controller_log="$LOG_ROOT/${dataset}_${method}_mode${mode}.log"
  mkdir -p "$output_dir"

  if [[ "$SKIP_EXISTING" == "1" ]] \
    && job_is_complete "$output_dir" "$controller_log"; then
    info "SKIP completed: $dataset / $method / mode${mode}"
    return
  fi

  info "START: $dataset / $method / mode${mode}"
  info "Checkpoint: $checkpoint"
  info "Output:     $output_dir"
  info "Log:        $controller_log"

  if [[ "$DRY_RUN" == "1" ]]; then
    info "DRY RUN: command not executed."
    return
  fi

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 \
      "$PYTHON_BIN" train.py \
      --cfg-path "$JOB_CFG" \
      --options \
      model.ckpt="$checkpoint" \
      model.use_grad_checkpoint=False \
      "${JOB_DATASET_KEY}.build_info.missing_mode=${mode}" \
      "${JOB_DATASET_KEY}.build_info.splits=[train,test]" \
      run.evaluate=True \
      run.max_epoch=1 \
      run.train_splits=[] \
      run.valid_splits=[] \
      'run.test_splits=["test"]' \
      run.distributed=False \
      run.wandb_log=False \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$controller_log"

  if ! job_is_complete "$output_dir" "$controller_log"; then
    error "Command exited but no test metrics were found: $dataset / $method / mode${mode}"
    exit 1
  fi

  info "DONE: $dataset / $method / mode${mode}"
}

write_summary() {
  EVAL_ROOT="$EVAL_ROOT" "$PYTHON_BIN" - <<'PY'
import csv
import ast
import glob
import json
import os
import re

root = os.environ["EVAL_ROOT"]
records = {}

def add_record(dataset, method, mode, log_path, row):
    key = (dataset, method, int(mode))
    candidate = (os.path.getmtime(log_path), log_path, row)
    if key not in records or candidate[0] > records[key][0]:
        records[key] = candidate

for log_path in glob.glob(os.path.join(root, "*", "*", "mode*", "20*", "log.txt")):
    relative = os.path.relpath(log_path, root).split(os.sep)
    if len(relative) < 5:
        continue
    dataset, method, mode = relative[0], relative[1], relative[2]
    metric_row = None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            try:
                row = json.loads(raw_line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            if "test_Corr" in row:
                metric_row = row
    if metric_row is None:
        continue
    add_record(dataset, method, mode.removeprefix("mode"), log_path, metric_row)

# Current test evaluation logs metrics as a Python dict in the controller log:
#   [test] Epoch 0 Results: {'MAE': ..., 'Corr': ...}
controller_pattern = re.compile(
    r"^(mosi|sims|mosei)_(direct|spi_sft|tgrf)_mode([0-6])\.log$"
)
result_pattern = re.compile(r"\[test\]\s+Epoch\s+.*?\s+Results:\s*(\{.*\})\s*$")
for log_path in glob.glob(os.path.join(root, "_controller_logs", "*_mode*.log")):
    name_match = controller_pattern.match(os.path.basename(log_path))
    if not name_match:
        continue
    metric_row = None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            result_match = result_pattern.search(raw_line)
            if not result_match:
                continue
            try:
                candidate_row = ast.literal_eval(result_match.group(1))
            except (SyntaxError, ValueError):
                continue
            if isinstance(candidate_row, dict) and "Corr" in candidate_row:
                metric_row = candidate_row
    if metric_row is not None:
        dataset, method, mode = name_match.groups()
        add_record(dataset, method, mode, log_path, metric_row)

def get_metric(row, name):
    return row.get(f"test_{name}", row.get(name))

fields = [
    "dataset", "method", "mode", "MAE", "Corr", "Non0_Acc2", "Non0_F1",
    "Has0_Acc2", "Has0_F1", "Mult_acc_5", "Mult_Acc7", "BLEU", "ROUGE",
    "BERTScore", "log_path",
]
summary_path = os.path.join(root, "test_metrics.tsv")
with open(summary_path, "w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    for (dataset, method, mode), (_, log_path, row) in sorted(records.items()):
        writer.writerow({
            "dataset": dataset,
            "method": method,
            "mode": mode,
            "MAE": get_metric(row, "MAE"),
            "Corr": get_metric(row, "Corr"),
            "Non0_Acc2": get_metric(row, "Non0_Acc2"),
            "Non0_F1": get_metric(row, "Non0_F1"),
            "Has0_Acc2": get_metric(row, "Has0_Acc2"),
            "Has0_F1": get_metric(row, "Has0_F1"),
            "Mult_acc_5": get_metric(row, "Mult_acc_5"),
            "Mult_Acc7": get_metric(row, "Mult_Acc7"),
            "BLEU": get_metric(row, "BLEU"),
            "ROUGE": get_metric(row, "ROUGE"),
            "BERTScore": get_metric(row, "BERTScore"),
            "log_path": log_path,
        })

print(summary_path)
PY
}

main() {
  require_path "$PROJECT_ROOT/train.py" "Training entry point"
  require_path "$CKPT_ROOT" "Checkpoint root"
  require_path "$PYTHON_BIN" "Python interpreter"

  info "Paper test evaluation"
  info "Datasets: $DATASETS"
  info "Methods:  $METHODS"
  info "Modes:    $MODES"
  info "GPU:      $GPU_ID"
  info "Eval root: $EVAL_ROOT"
  info "Skip existing: $SKIP_EXISTING"
  info "Dry run: $DRY_RUN"

  check_gpu_memory

  local dataset method mode
  for dataset in $DATASETS; do
    for method in $METHODS; do
      for mode in $MODES; do
        run_one "$dataset" "$method" "$mode"
      done
    done
  done

  local summary_path
  summary_path="$(write_summary)"
  info "All requested evaluations completed."
  info "Summary: $summary_path"
}

main "$@"
