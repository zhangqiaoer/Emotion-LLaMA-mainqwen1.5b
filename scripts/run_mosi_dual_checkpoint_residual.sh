#!/usr/bin/env bash
set -Eeuo pipefail

# MOSI 双 checkpoint 残差流程：
# 1. 用 TGRF-MTL checkpoint 离线生成 train/valid 想象描述；
# 2. 用强 Direct checkpoint 计算稳定情感锚点；
# 3. 冻结大模型与 Direct head，只训练 gate/residual 做受控修正。
#
# 这样训练和推理时只需加载一套 1.5B 模型，同时严格保留两条分支各自
# 擅长的能力。离线映射只包含 train/valid，不读取 test 标签或 test 描述。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
CFG_PATH="${CFG_PATH:-$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml}"
# 默认继续使用 MOSI；跨数据集 wrapper 显式传入 SIMS/MOSEI 的配置键，
# 复用同一套 checkpoint 选择、描述导出和无 test 泄漏约束。
DATASET_KEY="${DATASET_KEY:-datasets.mosi_imagination}"
IMAGINATION_ROOT="${IMAGINATION_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-tgrf-mtl}"
# 允许消融脚本显式记录描述生成器来源，避免将 SFT 或普通 GRPO
# 生成的描述误标为 TGRF-MTL。默认值保持历史流程的语义不变。
DESCRIPTION_SOURCE="${DESCRIPTION_SOURCE:-TGRF-MTL validation-best generated descriptions}"
DIRECT_ROOT="${DIRECT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-regression-ft-direct}"
PROBE_ROOT="${PROBE_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-imagination-description-probe}"
EXPORT_ROOT="${EXPORT_ROOT:-$CKPT_ROOT/dual_checkpoint_imagination_export}"
MAPPING_ROOT="${MAPPING_ROOT:-$CKPT_ROOT/dual_checkpoint_imagination_maps}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$CKPT_ROOT/save_checkpoint-mosi-qwen1.5b-dual-checkpoint-residual}"
GPU_ID="${GPU_ID:-0}"
MODE_ORDER="${MODE_ORDER:-6}"
PHASE="${PHASE:-all}"
MAX_EPOCH="${MAX_EPOCH:-12}"
INIT_LR="${INIT_LR:-5e-5}"
LAMBDA_CF="${LAMBDA_CF:-0.0}"
LAMBDA_ALIGN="${LAMBDA_ALIGN:-0.0}"
MODEL_STAGE="${MODEL_STAGE:-residual_only}"
FUSION_TYPE="${FUSION_TYPE:-concat}"
RESIDUAL_FORM="${RESIDUAL_FORM:-absolute}"
SEPARATE_IMAGINATION="${SEPARATE_IMAGINATION:-false}"
NEGATIVE_STRATEGY="${NEGATIVE_STRATEGY:-roll}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

select_checkpoint() {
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
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue
                if not isinstance(row, dict):
                    continue
                try:
                    best_corr = max(
                        best_corr,
                        float(row.get("valid_Corr", "-inf")),
                    )
                except (ValueError, TypeError):
                    continue
    ranked.append((best_corr, os.path.getmtime(checkpoint), checkpoint))
if not ranked:
    raise SystemExit(2)
print(max(ranked)[2])
PY
}

build_mapping() {
  local train_file="$1" valid_file="$2" mapping_path="$3" mode="$4" source_name="$5"
  "$PYTHON_BIN" - "$train_file" "$valid_file" "$mapping_path" "$mode" "$source_name" <<'PY'
import json
import os
import re
import sys

train_path, valid_path, output_path, mode, source_name = sys.argv[1:]
mapping = {}
split_counts = {}

def clean_description(text):
    # 防止生成器偶尔额外输出分数；双分支只允许使用语义描述。
    lines = []
    for line in str(text).splitlines():
        if re.match(r"^\s*\[Sentiment Score\]", line, flags=re.IGNORECASE):
            continue
        lines.append(line.rstrip())
    cleaned = "\n".join(lines).strip()
    return cleaned or "[No reliable missing-modality description]"

for split, path in (("train", train_path), ("valid", valid_path)):
    count = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id", "")).strip()
            if not sample_id:
                raise ValueError(f"{path}:{line_number} 缺少 sample_id")
            if sample_id in mapping:
                raise ValueError(f"外部描述 sample_id 重复：{sample_id}")
            mapping[sample_id] = {
                "description": clean_description(row.get("generated", "")),
                "split": split,
            }
            count += 1
    split_counts[split] = count

os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, "w", encoding="utf-8") as handle:
    json.dump(
        {
            "metadata": {
                "missing_mode": int(mode),
                "source": source_name,
                "split_counts": split_counts,
                "contains_test": False,
            },
            "mapping": mapping,
        },
        handle,
        ensure_ascii=False,
        indent=2,
    )
print(json.dumps(split_counts, ensure_ascii=False))
PY
}

case "$PHASE" in
  export|train|all) ;;
  *) fail "PHASE 只能是 export、train 或 all，当前值：$PHASE" ;;
esac
case "$MODEL_STAGE" in
  residual_only|residual_relation|imagination_probe|score_bottleneck|score_direct_control) ;;
  *) fail "MODEL_STAGE 不受支持：$MODEL_STAGE" ;;
esac
case "$FUSION_TYPE:$RESIDUAL_FORM" in
  concat:absolute|relational:absolute|relational:difference) ;;
  *) fail "不支持的融合设置：$FUSION_TYPE / $RESIDUAL_FORM" ;;
esac
[[ -f "$CFG_PATH" ]] || fail "配置不存在：$CFG_PATH"
mkdir -p "$EXPORT_ROOT" "$MAPPING_ROOT" "$OUTPUT_ROOT"

for mode in $MODE_ORDER; do
  mapping_path="$MAPPING_ROOT/mode${mode}_train_valid.json"

  if [[ "$PHASE" == "export" || "$PHASE" == "all" ]]; then
    imagination_checkpoint="$(select_checkpoint "$IMAGINATION_ROOT/mode${mode}")" \
      || fail "找不到 TGRF-MTL checkpoint：$IMAGINATION_ROOT/mode${mode}"
    export_dir="$EXPORT_ROOT/mode${mode}"
    export_log="$EXPORT_ROOT/mode${mode}.log"
    info "描述导出 mode${mode}：$imagination_checkpoint"
    if [[ "$SKIP_EXISTING" == "1" && -f "$mapping_path" ]]; then
      info "跳过已有映射：$mapping_path"
    elif [[ "$DRY_RUN" == "1" ]]; then
      info "DRY_RUN：将生成 $mapping_path"
    else
      mkdir -p "$export_dir"
      (
        cd "$PROJECT_ROOT"
        CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 "$PYTHON_BIN" train.py \
          --cfg-path "$CFG_PATH" \
          --options \
          model.ckpt="$imagination_checkpoint" \
          model.use_grad_checkpoint=False \
          model.gated_training_stage=direct_warmup \
          model.gated_imagination_control=normal \
          "$DATASET_KEY.build_info.missing_mode=$mode" \
          "$DATASET_KEY.build_info.include_sentiment_in_answer=False" \
          "$DATASET_KEY.build_info.external_description_path=" \
          run.evaluate=True run.max_epoch=1 \
          run.train_splits=[] run.valid_splits=[] \
          'run.test_splits=["train","valid"]' \
          run.distributed=False run.wandb_log=False \
          run.output_dir="$export_dir"
      ) 2>&1 | tee "$export_log"

      train_file="$(find "$export_dir" -type f -name 'sample_results_train_*.jsonl' -print0 | xargs -0 -r ls -t | head -n 1)"
      valid_file="$(find "$export_dir" -type f -name 'sample_results_valid_*.jsonl' -print0 | xargs -0 -r ls -t | head -n 1)"
      [[ -f "$train_file" ]] || fail "没有生成 train 描述：$export_dir"
      [[ -f "$valid_file" ]] || fail "没有生成 valid 描述：$export_dir"
      build_mapping "$train_file" "$valid_file" "$mapping_path" "$mode" "$DESCRIPTION_SOURCE"
      info "外部描述映射已生成：$mapping_path"
    fi
  fi

  if [[ "$PHASE" == "train" || "$PHASE" == "all" ]]; then
    [[ "$DRY_RUN" == "1" || -f "$mapping_path" ]] \
      || fail "训练前缺少外部描述映射：$mapping_path"
    direct_checkpoint="$(select_checkpoint "$DIRECT_ROOT/mode${mode}")" \
      || fail "找不到 Direct checkpoint：$DIRECT_ROOT/mode${mode}"
    LOAD_OPTIONS=(model.ckpt="$direct_checkpoint")
    if [[ "$MODEL_STAGE" == "score_bottleneck" || "$MODEL_STAGE" == "score_direct_control" ]]; then
      probe_checkpoint="$(select_checkpoint "$PROBE_ROOT/mode${mode}")" \
        || fail "找不到想象描述探针 checkpoint：$PROBE_ROOT/mode${mode}"
      # 先恢复 Direct，再恢复描述探针；新的分数融合头保持零初始化。
      LOAD_OPTIONS=(
        model.base_ckpt="$direct_checkpoint"
        model.relation_ckpt="$probe_checkpoint"
      )
      info "描述探针：$probe_checkpoint"
    fi
    output_dir="$OUTPUT_ROOT/mode${mode}"
    train_log="$OUTPUT_ROOT/mode${mode}.log"
    info "双 checkpoint residual mode${mode}"
    info "Direct 锚点：$direct_checkpoint"
    info "想象描述：$mapping_path"
    info "描述来源：$DESCRIPTION_SOURCE"
    info "融合设置：$MODEL_STAGE / $FUSION_TYPE / $RESIDUAL_FORM"
    info "独立描述编码：$SEPARATE_IMAGINATION"
    info "想象负例策略：$NEGATIVE_STRATEGY"
    if [[ "$SKIP_EXISTING" == "1" ]] \
      && find "$output_dir" -type f -name checkpoint_best.pth -print -quit \
        | grep -q .; then
      info "跳过已有训练结果：$output_dir"
    elif [[ "$DRY_RUN" == "1" ]]; then
      info "DRY_RUN：将输出到 $output_dir"
    else
      mkdir -p "$output_dir"
      (
        cd "$PROJECT_ROOT"
        CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONNOUSERSITE=1 "$PYTHON_BIN" train.py \
          --cfg-path "$CFG_PATH" \
          --options \
          "${LOAD_OPTIONS[@]}" \
          model.gated_training_stage="$MODEL_STAGE" \
          model.gated_probe_init_seed="$SEED" \
          model.gated_fusion_type="$FUSION_TYPE" \
          model.gated_relation_residual_form="$RESIDUAL_FORM" \
          model.gated_separate_imagination_encoding="$SEPARATE_IMAGINATION" \
          model.gated_negative_strategy="$NEGATIVE_STRATEGY" \
          model.gated_lambda_sent=1.0 \
          model.gated_lambda_desc=0.0 \
          model.gated_lambda_cons=0.0 \
          model.gated_lambda_cf="$LAMBDA_CF" \
          model.gated_lambda_align="$LAMBDA_ALIGN" \
          model.gated_imagination_control=external \
          model.gated_external_description_path="$mapping_path" \
          "$DATASET_KEY.build_info.missing_mode=$mode" \
          "$DATASET_KEY.build_info.include_sentiment_in_answer=False" \
          "$DATASET_KEY.build_info.external_description_path=$mapping_path" \
          run.max_epoch="$MAX_EPOCH" \
          run.init_lr="$INIT_LR" \
          run.seed="$SEED" \
          run.output_dir="$output_dir"
      ) 2>&1 | tee "$train_log"
    fi
  fi
done

info "双 checkpoint 阶段完成：PHASE=$PHASE；OUTPUT_ROOT=$OUTPUT_ROOT"
