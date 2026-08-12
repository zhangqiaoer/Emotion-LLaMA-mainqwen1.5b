#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI 分数瓶颈的最终 test-only 自动化评测。
#
# 流程分为两个互不混用的阶段：
# 1. export：使用 validation-best TGRF-MTL checkpoint 仅根据 test 可见输入
#    生成缺失模态描述，并保存独立的 test mapping；
# 2. eval：依次恢复 validation-best Direct、描述探针和分数瓶颈 checkpoint，
#    在 correct/zero/global-shuffle/opposite-polarity 四种描述条件下评测。
#
# test mapping 永远不会参与训练。opposite-polarity 使用 test 标签选择反极性来源，
# 因而只属于 oracle stress test，不能描述为部署时可用的输入构造方法。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml}"

IMAGINATION_ROOT="${IMAGINATION_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-tgrf-mtl}"
DIRECT_ROOT="${DIRECT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-direct}"
PROBE_ROOT="${PROBE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-imagination-description-probe}"
BOTTLENECK_ROOT="${BOTTLENECK_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-score-bottleneck}"

EXPORT_ROOT="${EXPORT_ROOT:-$CKPT_ROOT/score_bottleneck_test_description_export}"
MAPPING_ROOT="${MAPPING_ROOT:-$CKPT_ROOT/score_bottleneck_test_maps}"
CONTROL_ROOT="${CONTROL_ROOT:-$CKPT_ROOT/score_bottleneck_test_control_maps}"
EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/score_bottleneck_test_eval}"

GPU_ID="${GPU_ID:-1}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
PHASE="${PHASE:-all}"
CONTROLS="${CONTROLS:-external zero global_shuffle opposite_shuffle}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MIN_FREE_MB="${MIN_FREE_MB:-8000}"
DRY_RUN="${DRY_RUN:-0}"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

case "$PHASE" in
  export|eval|all) ;;
  *) fail "PHASE 只能是 export、eval 或 all，当前值：$PHASE" ;;
esac

[[ -f "$CFG_PATH" ]] || fail "配置文件不存在：$CFG_PATH"
[[ -f "$PROJECT_ROOT/scripts/run_mosi_gated_imagination_controls.sh" ]] \
  || fail "缺少内容控制评测脚本"
[[ -f "$PROJECT_ROOT/scripts/build_gated_global_shuffle.py" ]] \
  || fail "缺少 shuffle 映射构造脚本"
mkdir -p "$EXPORT_ROOT" "$MAPPING_ROOT" "$CONTROL_ROOT" "$EVAL_ROOT"

check_gpu() {
  local free_mb
  free_mb="$(
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
      | sed -n "$((GPU_ID + 1))p" \
      | tr -d '[:space:]'
  )"
  [[ -n "$free_mb" ]] || fail "无法读取 GPU ${GPU_ID} 空闲显存"
  info "GPU ${GPU_ID} 空闲显存：${free_mb} MiB"
  (( free_mb >= MIN_FREE_MB )) \
    || fail "GPU ${GPU_ID} 至少需要 ${MIN_FREE_MB} MiB 空闲显存"
}

select_checkpoint() {
  # 只按 validation Corr 选择 checkpoint，绝不读取 test 指标做模型选择。
  "$PYTHON_BIN" - "$1" <<'PY'
import glob
import json
import os
import sys

mode_dir = sys.argv[1]
ranked = []
for checkpoint in glob.glob(os.path.join(mode_dir, "20*", "checkpoint_best.pth")):
    best_corr = float("-inf")
    log_path = os.path.join(os.path.dirname(checkpoint), "log.txt")
    if os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                value = row.get("valid_Corr", row.get("valid_agg_metrics"))
                if value is not None:
                    try:
                        best_corr = max(best_corr, float(value))
                    except (TypeError, ValueError):
                        pass
    ranked.append((best_corr, os.path.getmtime(checkpoint), checkpoint))

if not ranked:
    raise SystemExit(2)
print(max(ranked)[2])
PY
}

build_test_mapping() {
  local prediction_file="$1"
  local mapping_path="$2"
  local mode="$3"
  "$PYTHON_BIN" - "$prediction_file" "$mapping_path" "$mode" <<'PY'
import json
import os
import re
import sys

input_path, output_path, mode = sys.argv[1:]
mapping = {}

def clean_description(text):
    # test mapping 只保留描述，防止生成器偶尔附带情感分数字段。
    lines = []
    for line in str(text).splitlines():
        if re.match(r"^\s*\[Sentiment Score\]", line, flags=re.IGNORECASE):
            continue
        lines.append(line.rstrip())
    cleaned = "\n".join(lines).strip()
    return cleaned or "[No reliable missing-modality description]"

with open(input_path, "r", encoding="utf-8") as handle:
    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id", "")).strip()
        if not sample_id:
            raise ValueError(f"{input_path}:{line_number} 缺少 sample_id")
        if sample_id in mapping:
            raise ValueError(f"test mapping 中 sample_id 重复：{sample_id}")
        mapping[sample_id] = {
            "description": clean_description(row.get("generated", "")),
            "split": "test",
        }

os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, "w", encoding="utf-8") as handle:
    json.dump(
        {
            "metadata": {
                "missing_mode": int(mode),
                "source": "TGRF-MTL validation-best generated test descriptions",
                "split_counts": {"test": len(mapping)},
                "contains_test": True,
                "used_for_training": False,
            },
            "mapping": mapping,
        },
        handle,
        ensure_ascii=False,
        indent=2,
    )
print(json.dumps({"test": len(mapping), "path": output_path}, ensure_ascii=False))
PY
}

export_one() {
  local mode="$1"
  local mapping_path="$MAPPING_ROOT/mode${mode}_test.json"
  local control_dir="$CONTROL_ROOT/mode${mode}"
  local export_dir="$EXPORT_ROOT/mode${mode}"
  local export_log="$EXPORT_ROOT/mode${mode}.log"
  local imagination_checkpoint prediction_file

  if [[ "$SKIP_EXISTING" == "1" \
      && -f "$mapping_path" \
      && -f "$control_dir/global_shuffle_seed${SEED}.json" \
      && -f "$control_dir/opposite_shuffle_seed${SEED}.json" ]]; then
    info "跳过已有 test mapping：mode${mode}"
    return
  fi

  imagination_checkpoint="$(select_checkpoint "$IMAGINATION_ROOT/mode${mode}")" \
    || fail "找不到 TGRF-MTL validation-best checkpoint：mode${mode}"
  info "导出 test 描述：mode${mode}"
  info "TGRF-MTL checkpoint：$imagination_checkpoint"

  if [[ "$DRY_RUN" == "1" ]]; then
    info "DRY_RUN：将生成 $mapping_path 和两种 test 控制映射"
    return
  fi

  mkdir -p "$export_dir" "$control_dir"
  (
    cd "$PROJECT_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 "$PYTHON_BIN" train.py \
      --cfg-path "$CFG_PATH" \
      --options \
      model.ckpt="$imagination_checkpoint" \
      model.use_grad_checkpoint=False \
      model.gated_training_stage=direct_warmup \
      model.gated_imagination_control=normal \
      datasets.mosi_imagination.build_info.missing_mode="$mode" \
      datasets.mosi_imagination.build_info.include_sentiment_in_answer=False \
      datasets.mosi_imagination.build_info.external_description_path="" \
      'datasets.mosi_imagination.build_info.splits=[train,test]' \
      run.evaluate=True run.max_epoch=1 \
      run.train_splits=[] run.valid_splits=[] \
      'run.test_splits=["test"]' \
      run.distributed=False run.wandb_log=False \
      run.output_dir="$export_dir"
  ) 2>&1 | tee "$export_log"

  prediction_file="$(
    find "$export_dir" -type f -name 'sample_results_test_*.jsonl' \
      -print0 | xargs -0 -r ls -t | head -n 1
  )"
  [[ -f "$prediction_file" ]] \
    || fail "没有生成 test 逐样本描述：mode${mode}"
  build_test_mapping "$prediction_file" "$mapping_path" "$mode"

  # global shuffle 是不使用标签的跨视频错配；opposite shuffle 使用 test 标签，
  # 只能作为 oracle stress test，脚本不会把它用于训练或模型选择。
  "$PYTHON_BIN" "$PROJECT_ROOT/scripts/build_gated_global_shuffle.py" \
    --input "$prediction_file" \
    --output-dir "$control_dir" \
    --seed "$SEED"
  info "test mapping 与控制映射已生成：mode${mode}"
}

eval_one() {
  local mode="$1"
  local mapping_path="$MAPPING_ROOT/mode${mode}_test.json"
  local control_dir="$CONTROL_ROOT/mode${mode}"

  if [[ "$DRY_RUN" != "1" ]]; then
    [[ -f "$mapping_path" ]] || fail "缺少 test mapping：$mapping_path"
    [[ -f "$control_dir/global_shuffle_seed${SEED}.json" ]] \
      || fail "缺少 global shuffle：mode${mode}"
    [[ -f "$control_dir/opposite_shuffle_seed${SEED}.json" ]] \
      || fail "缺少 opposite shuffle：mode${mode}"
  fi

  info "开始冻结 test 评测：mode${mode}"
  GPU_ID="$GPU_ID" \
  MODE_ORDER="$mode" \
  CONTROLS="$CONTROLS" \
  CHECKPOINT_KIND=best \
  SPLIT=test \
  SKIP_EXISTING="$SKIP_EXISTING" \
  DRY_RUN="$DRY_RUN" \
  MODEL_STAGE=score_bottleneck \
  FUSION_TYPE=concat \
  RELATION_RESIDUAL_FORM=absolute \
  SEPARATE_IMAGINATION=true \
  RESIDUAL_ROOT="$BOTTLENECK_ROOT" \
  WARMUP_ROOT="$DIRECT_ROOT" \
  PROBE_ROOT="$PROBE_ROOT" \
  EVAL_ROOT="$EVAL_ROOT" \
  NORMAL_DESCRIPTION_PATH="$mapping_path" \
  GLOBAL_SHUFFLE_PATH="$control_dir/global_shuffle_seed${SEED}.json" \
  OPPOSITE_SHUFFLE_PATH="$control_dir/opposite_shuffle_seed${SEED}.json" \
  bash "$PROJECT_ROOT/scripts/run_mosi_gated_imagination_controls.sh"
}

write_summary() {
  EVAL_ROOT="$EVAL_ROOT" "$PYTHON_BIN" - <<'PY'
import ast
import csv
import glob
import os
import re

root = os.environ["EVAL_ROOT"]
pattern = re.compile(r"\[test\].*Results:\s*(\{.*\})")
records = []
for log_path in glob.glob(os.path.join(root, "_controller_logs", "test_best_*_mode*.log")):
    name = os.path.basename(log_path)
    match_name = re.fullmatch(r"test_best_(.+)_mode(\d+)\.log", name)
    if not match_name:
        continue
    control, mode = match_name.groups()
    metrics = None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = pattern.search(line)
            if match:
                metrics = ast.literal_eval(match.group(1))
    if metrics is not None:
        records.append((int(mode), control, metrics, log_path))

columns = [
    "mode", "control", "MAE", "Corr", "Non0_Acc2", "Non0_F1",
    "Has0_Acc2", "Has0_F1", "Mult_acc_5", "Mult_Acc7", "log_path",
]
summary_path = os.path.join(root, "test_metrics.tsv")
with open(summary_path, "w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
    writer.writeheader()
    for mode, control, metrics, log_path in sorted(records):
        row = {"mode": mode, "control": control, "log_path": log_path}
        row.update({key: metrics.get(key, "") for key in columns[2:-1]})
        writer.writerow(row)
print(f"已汇总 {len(records)} 条 test 结果：{summary_path}")
PY
}

if [[ "$DRY_RUN" != "1" ]]; then
  check_gpu
fi

for mode in $MODE_ORDER; do
  if [[ "$PHASE" == "export" || "$PHASE" == "all" ]]; then
    export_one "$mode"
  fi
  if [[ "$PHASE" == "eval" || "$PHASE" == "all" ]]; then
    eval_one "$mode"
  fi
done

if [[ "$DRY_RUN" != "1" && "$PHASE" != "export" ]]; then
  write_summary
fi

info "MOSI 分数瓶颈 test 流程完成：PHASE=$PHASE"
