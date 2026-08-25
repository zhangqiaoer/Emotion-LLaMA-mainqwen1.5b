#!/usr/bin/env bash
# 单卡完成指定 MOSI split 的 K=4 TGRF 想象可靠性资产生成：
# 随机生成描述 -> 冻结 probe 打分 -> 候选一致性汇总；valid 可选分组嵌套 CV。
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml}"
MODE="${MODE:?必须设置 MODE，例如 MODE=2}"
GPU_ID="${GPU_ID:?必须设置 GPU_ID}"
SPLIT="${SPLIT:-valid}"
RUN_GATE_CV="${RUN_GATE_CV:-auto}"
MAX_DIRECT_SCORE_RANGE="${MAX_DIRECT_SCORE_RANGE:-}"
K="${K:-4}"
# 当前 SFT 描述模型在低温下分布很尖；开放解码参数，确保正式实验获得真实候选差异。
TOP_P="${TOP_P:-0.98}"
TEMPERATURE="${TEMPERATURE:-1.2}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.10}"
SEED_BASE="${SEED_BASE:-4200}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MIN_FREE_MB="${MIN_FREE_MB:-8000}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$CKPT_ROOT/mosi_tgrf_k4_reliability}"

TGRF_ROOT="${TGRF_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-tgrf-mtl}"
DIRECT_ROOT="${DIRECT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-direct}"
PROBE_ROOT="${PROBE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-imagination-description-probe}"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

case "$MODE" in 2|3|6) ;; *) fail "首轮只允许 MODE=2/3/6，当前为 $MODE" ;; esac
case "$SPLIT" in train|valid) ;; *) fail "SPLIT 只允许 train/valid，当前为 $SPLIT" ;; esac
# train 样本更多，依据全量审计使用 0.03；valid 继续保持更严格的 0.02。
if [[ -z "$MAX_DIRECT_SCORE_RANGE" ]]; then
  [[ "$SPLIT" == "train" ]] && MAX_DIRECT_SCORE_RANGE=0.03 || MAX_DIRECT_SCORE_RANGE=0.02
fi
if [[ "$RUN_GATE_CV" == "auto" ]]; then
  [[ "$SPLIT" == "valid" ]] && RUN_GATE_CV=1 || RUN_GATE_CV=0
fi
case "$RUN_GATE_CV" in 0|1) ;; *) fail "RUN_GATE_CV 只允许 auto/0/1" ;; esac
[[ "$K" -ge 2 ]] || fail "K 至少为 2"
for path in "$CFG_PATH" "$TGRF_ROOT/mode$MODE" "$DIRECT_ROOT/mode$MODE" "$PROBE_ROOT/mode$MODE"; do
  [[ -e "$path" ]] || fail "缺少前置资产：$path"
done

free_mb="$({ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" || true; } | head -n1 | tr -d ' ')"
[[ "$free_mb" =~ ^[0-9]+$ ]] || fail "无法读取 GPU$GPU_ID 空闲显存"
(( free_mb >= MIN_FREE_MB )) || fail "GPU$GPU_ID 空闲显存 ${free_mb}MB，小于 ${MIN_FREE_MB}MB"

select_latest_best() {
  find "$1" -mindepth 2 -maxdepth 2 -type f -name checkpoint_best.pth \
    -print0 | xargs -0 -r ls -t | head -n1
}

tgrf_checkpoint="$(select_latest_best "$TGRF_ROOT/mode$MODE")"
[[ -f "$tgrf_checkpoint" ]] || fail "找不到 TGRF-MTL best checkpoint"

mode_root="$OUTPUT_ROOT/mode$MODE/$SPLIT"
mkdir -p "$mode_root"
probe_files=()

for ((candidate_index=0; candidate_index<K; candidate_index++)); do
  candidate_seed=$((SEED_BASE + MODE * 100 + candidate_index))
  candidate_root="$mode_root/candidate$candidate_index"
  generation_root="$candidate_root/generation"
  generation_log="$candidate_root/generation.log"
  mapping_path="$candidate_root/description_map.json"
  probe_eval_root="$candidate_root/probe_eval"
  mkdir -p "$candidate_root"

  if [[ "$SKIP_EXISTING" != "1" || ! -f "$mapping_path" ]]; then
    info "mode$MODE split=$SPLIT candidate$candidate_index：随机生成描述，seed=$candidate_seed"
    mkdir -p "$generation_root"
    (
      cd "$PROJECT_ROOT"
      CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 "$PYTHON_BIN" train.py \
        --cfg-path "$CFG_PATH" \
        --options \
        model.ckpt="$tgrf_checkpoint" \
        model.use_grad_checkpoint=False \
        model.gated_training_stage=direct_warmup \
        model.gated_imagination_control=normal \
        datasets.mosi_imagination.build_info.missing_mode="$MODE" \
        datasets.mosi_imagination.build_info.include_sentiment_in_answer=False \
        datasets.mosi_imagination.build_info.external_description_path= \
        run.evaluate=True run.max_epoch=1 \
        run.train_splits=[] run.valid_splits=[] \
        "run.test_splits=[\"$SPLIT\"]" \
        run.distributed=False run.wandb_log=False \
        run.seed="$candidate_seed" \
        run.val_do_sample=True run.val_top_p="$TOP_P" \
        run.val_temperature="$TEMPERATURE" \
        run.val_repetition_penalty="$REPETITION_PENALTY" \
        run.output_dir="$generation_root"
    ) 2>&1 | tee "$generation_log"

    generation_file="$(find "$generation_root" -type f -name "sample_results_${SPLIT}_*.jsonl" -print0 | xargs -0 -r ls -t | head -n1)"
    [[ -f "$generation_file" ]] || fail "candidate$candidate_index 未生成 $SPLIT JSONL"
    GENERATION_FILE="$generation_file" MAPPING_PATH="$mapping_path" MODE="$MODE" \
      MAPPING_SPLIT="$SPLIT" \
      CANDIDATE_INDEX="$candidate_index" CANDIDATE_SEED="$candidate_seed" \
      DECODING_TOP_P="$TOP_P" DECODING_TEMPERATURE="$TEMPERATURE" \
      DECODING_REPETITION_PENALTY="$REPETITION_PENALTY" \
      "$PYTHON_BIN" - <<'PY'
import json
import os

source = os.environ["GENERATION_FILE"]
output = os.environ["MAPPING_PATH"]
split = os.environ["MAPPING_SPLIT"]
mapping = {}
with open(source, "r", encoding="utf-8") as handle:
    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id", ""))
        if not sample_id:
            raise ValueError(f"{source}:{line_number} 缺少 sample_id")
        if sample_id in mapping:
            raise ValueError(f"{source} 出现重复 sample_id={sample_id}")
        mapping[sample_id] = {
            "description": str(row.get("generated", "")).strip(),
            "split": split,
        }
if not mapping:
    raise ValueError(f"生成结果为空：{source}")
with open(output, "w", encoding="utf-8") as handle:
    json.dump(
        {
            "metadata": {
                "missing_mode": int(os.environ["MODE"]),
                "candidate_index": int(os.environ["CANDIDATE_INDEX"]),
                "seed": int(os.environ["CANDIDATE_SEED"]),
                "do_sample": True,
                "top_p": float(os.environ["DECODING_TOP_P"]),
                "temperature": float(os.environ["DECODING_TEMPERATURE"]),
                "repetition_penalty": float(
                    os.environ["DECODING_REPETITION_PENALTY"]
                ),
                "split_counts": {split: len(mapping)},
                "contains_test": False,
                "source_file": source,
            },
            "mapping": mapping,
        },
        handle,
        ensure_ascii=False,
        indent=2,
    )
print(json.dumps({"samples": len(mapping), "output": output}, ensure_ascii=False))
PY
  else
    info "mode$MODE split=$SPLIT candidate$candidate_index：复用已有描述映射"
  fi

  info "mode$MODE split=$SPLIT candidate$candidate_index：冻结 probe 打分"
  PROJECT_ROOT="$PROJECT_ROOT" CKPT_ROOT="$CKPT_ROOT" PYTHON_BIN="$PYTHON_BIN" \
    CFG_PATH="$CFG_PATH" DATASET_KEY=datasets.mosi_imagination \
    GPU_ID="$GPU_ID" MODE_ORDER="$MODE" CONTROLS=external SPLIT="$SPLIT" \
    CHECKPOINT_KIND=best MODEL_STAGE=imagination_probe \
    RESIDUAL_ROOT="$PROBE_ROOT" WARMUP_ROOT="$DIRECT_ROOT" \
    PROBE_ROOT="$PROBE_ROOT" EVAL_ROOT="$probe_eval_root" \
    NORMAL_DESCRIPTION_PATH="$mapping_path" SEPARATE_IMAGINATION=true \
    SKIP_EXISTING="$SKIP_EXISTING" \
    bash "$PROJECT_ROOT/scripts/run_mosi_gated_imagination_controls.sh"

  probe_file="$(find "$probe_eval_root" -type f -name "sample_results_${SPLIT}_*.jsonl" -print0 | xargs -0 -r ls -t | head -n1)"
  [[ -f "$probe_file" ]] || fail "candidate$candidate_index 未生成 probe JSONL"
  probe_files+=("$probe_file")
done

summary_input="$mode_root/k${K}_${SPLIT}_probe_summary.jsonl"
build_args=()
for probe_file in "${probe_files[@]}"; do
  build_args+=(--input "$probe_file")
done
"$PYTHON_BIN" "$PROJECT_ROOT/scripts/build_multicandidate_probe_summary.py" \
  --mode "$MODE" --expected-candidates "$K" \
  --max-direct-score-range "$MAX_DIRECT_SCORE_RANGE" \
  "${build_args[@]}" --output "$summary_input"

if [[ "$RUN_GATE_CV" == "1" ]]; then
  gate_output="$mode_root/gate_cv"
  "$PYTHON_BIN" "$PROJECT_ROOT/scripts/analyze_reliability_gate_cv.py" \
    --input "$MODE=$summary_input" \
    --output-dir "$gate_output" \
    --folds 5 --inner-folds 4 --seed 42 --margin 0.05 --bootstrap 10000
fi

touch "$mode_root/.$SPLIT.done"
info "mode$MODE split=$SPLIT K=$K 多候选可靠性资产完成：$summary_input"
