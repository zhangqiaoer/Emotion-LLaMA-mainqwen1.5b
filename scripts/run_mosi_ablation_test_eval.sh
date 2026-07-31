#!/usr/bin/env bash
set -Eeuo pipefail

# Test-only evaluation for MOSI checkpoints already selected on validation.
# It never trains or overwrites a checkpoint. Results are written below EVAL_ROOT.
#
# Default jobs: sentiment-only, w/o-SFT-anchor, matched Standard GRPO; modes 2/3/6.
# Example:
#   GPU_ID=2 bash scripts/run_mosi_ablation_test_eval.sh
#   METHODS="sentiment_only no_sft_anchor" MODES="2 3 6" GPU_ID=2 bash scripts/run_mosi_ablation_test_eval.sh

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-2}"
METHODS="${METHODS:-sentiment_only no_sft_anchor standard_grpo_matched}"
MODES="${MODES:-2 3 6}"
EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/paper_secondary_test_eval}"
LOG_ROOT="$EVAL_ROOT/_controller_logs"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MIN_FREE_MB="${MIN_FREE_MB:-8000}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$EVAL_ROOT" "$LOG_ROOT"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

check_gpu() {
  local free_mb
  free_mb="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n "$((GPU_ID + 1))p" | tr -d '[:space:]')"
  [[ -n "$free_mb" ]] || fail "Cannot read free memory for GPU ${GPU_ID}."
  info "GPU ${GPU_ID} free memory: ${free_mb} MiB."
  (( free_mb >= MIN_FREE_MB )) || fail "GPU ${GPU_ID} needs at least ${MIN_FREE_MB} MiB free memory."
}

resolve_method() {
  case "$1" in
    sentiment_only)
      ENTRY="$PROJECT_ROOT/train.py"
      CFG="$PROJECT_ROOT/train_configs/qwenmosi_grpo.yaml"
      ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-sentiment-only"
      ;;
    no_sft_anchor)
      ENTRY="$PROJECT_ROOT/train.py"
      CFG="$PROJECT_ROOT/train_configs/qwenmosi_grpo.yaml"
      ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-no-sft-anchor"
      ;;
    standard_grpo_matched)
      ENTRY="$PROJECT_ROOT/train_standard_grpo.py"
      CFG="$PROJECT_ROOT/train_configs/qwenmosi_standard_grpo.yaml"
      ROOT="$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-standard-grpo-matched"
      ;;
    *) fail "Unsupported method: $1" ;;
  esac
  [[ -f "$ENTRY" ]] || fail "Missing entry point: $ENTRY"
  [[ -f "$CFG" ]] || fail "Missing config: $CFG"
  [[ -d "$ROOT" ]] || fail "Missing checkpoint root: $ROOT"
}

select_checkpoint() {
  "$PYTHON_BIN" - "$1" <<'PY'
import glob, json, os, sys
mode_dir = sys.argv[1]
candidates = glob.glob(os.path.join(mode_dir, '20*', 'checkpoint_best.pth'))
if not candidates:
    raise SystemExit(2)
ranked = []
for ckpt in candidates:
    score = float('-inf')
    log = os.path.join(os.path.dirname(ckpt), 'log.txt')
    if os.path.isfile(log):
        for line in open(log, encoding='utf-8', errors='ignore'):
            try:
                row = json.loads(line)
                score = max(score, float(row.get('valid_agg_metrics', row.get('valid_Corr', float('-inf')))))
            except Exception:
                pass
    ranked.append((score, os.path.getmtime(ckpt), ckpt))
print(max(ranked)[2])
PY
}

is_complete() {
  [[ -f "$1" ]] && grep -qE '\[test\].*Results:.*Corr' "$1"
}

run_one() {
  local method="$1" mode="$2" checkpoint output_dir log
  resolve_method "$method"
  checkpoint="$(select_checkpoint "$ROOT/mode${mode}")" || fail "No validation-best checkpoint: ${ROOT}/mode${mode}"
  output_dir="$EVAL_ROOT/mosi/$method/mode${mode}"
  log="$LOG_ROOT/mosi_${method}_mode${mode}.log"
  mkdir -p "$output_dir"

  if [[ "$SKIP_EXISTING" == 1 ]] && is_complete "$log"; then
    info "SKIP completed: ${method} / m${mode}"
    return
  fi
  info "START: ${method} / m${mode}"
  info "Checkpoint: ${checkpoint}"
  [[ "$DRY_RUN" == 1 ]] && return

  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 "$PYTHON_BIN" "$ENTRY" \
      --cfg-path "$CFG" \
      --options \
      model.ckpt="$checkpoint" \
      model.use_grad_checkpoint=False \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      'datasets.mosi_imagination.build_info.splits=[train,test]' \
      run.evaluate=True run.max_epoch=1 run.train_splits=[] run.valid_splits=[] \
      'run.test_splits=["test"]' run.distributed=False run.wandb_log=False \
      run.output_dir="$output_dir"
  ) 2>&1 | tee "$log"
  is_complete "$log" || fail "No test Corr found in ${log}"
  info "DONE: ${method} / m${mode}"
}

check_gpu
for method in $METHODS; do
  for mode in $MODES; do
    run_one "$method" "$mode"
  done
done
info "All requested test evaluations finished. Logs: $LOG_ROOT"
