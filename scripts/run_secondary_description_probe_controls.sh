#!/usr/bin/env bash
set -Eeuo pipefail

# MOSEI/CH-SIMS description-only probe 的 validation 内容控制：
# Correct 使用与样本匹配的 TGRF 描述，Zero 移除描述表示，Global-shuffle
# 在同一 split 内做确定性错配。三组共享同一个 validation-best checkpoint，
# 不重新训练，也不读取 test 数据或 test 指标。

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
DATASET="${DATASET:-sims}"
GPU_ID="${GPU_ID:-2}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
CONTROLS="${CONTROLS:-external zero global_shuffle}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

case "$DATASET" in
  mosi)
    # MOSI reward-stage 消融通过外层 wrapper 显式传入正式 v2grpo
    # 描述映射和探针；此处只补齐数据配置，不改变历史默认路径。
    CFG_PATH="$PROJECT_ROOT/train_configs/qwenmosi_gated.yaml"
    DATASET_KEY="datasets.mosi_imagination"
    PREFIX=mosi
    ;;
  mosei)
    CFG_PATH="$PROJECT_ROOT/train_configs/qwenmosei_gated.yaml"
    DATASET_KEY="datasets.mosi_imagination"
    PREFIX=mosei
    ;;
  sims)
    CFG_PATH="$PROJECT_ROOT/train_configs/qwensims_gated.yaml"
    DATASET_KEY="datasets.sims_imagination"
    PREFIX=sims
    ;;
  *) fail "DATASET 只能是 mosi、mosei 或 sims，当前值：$DATASET" ;;
esac

DIRECT_ROOT="${DIRECT_ROOT:-$CKPT_ROOT/save_checkpoint-${PREFIX}-qwen1.5b-regression-ft-direct}"
PROBE_ROOT="${PROBE_ROOT:-$CKPT_ROOT/save_checkpoint-${PREFIX}-qwen1.5b-imagination-description-probe}"
MAPPING_ROOT="${MAPPING_ROOT:-$CKPT_ROOT/${PREFIX}_dual_checkpoint_imagination_maps}"
CONTROL_MAP_ROOT="${CONTROL_MAP_ROOT:-$CKPT_ROOT/${PREFIX}_description_probe_control_maps}"
EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/${PREFIX}_description_probe_validation_controls}"
mkdir -p "$CONTROL_MAP_ROOT" "$EVAL_ROOT"

build_global_shuffle() {
  local correct_path="$1" shuffled_path="$2" mode="$3"
  "$PYTHON_BIN" - "$correct_path" "$shuffled_path" "$SEED" "$mode" <<'PY'
import json
import os
import random
import sys

source_path, output_path, seed, mode = sys.argv[1:]
with open(source_path, encoding="utf-8") as handle:
    payload = json.load(handle)
mapping = payload.get("mapping", payload)

# 每个 split 独立进行无自配对的循环错配，杜绝 train/valid 交叉和标签泄漏。
groups = {}
for sample_id, value in mapping.items():
    split = value.get("split", "unknown") if isinstance(value, dict) else "unknown"
    groups.setdefault(split, []).append(str(sample_id))

shuffled_mapping = {}
rng = random.Random(int(seed) + int(mode))
for split, sample_ids in sorted(groups.items()):
    ordered = sorted(sample_ids)
    rng.shuffle(ordered)
    if len(ordered) < 2:
        raise ValueError(f"split={split!r} 样本不足，无法构造错配描述")
    for index, target_id in enumerate(ordered):
        source_id = ordered[(index + 1) % len(ordered)]
        source_value = mapping[source_id]
        description = (
            source_value.get("description", "")
            if isinstance(source_value, dict)
            else str(source_value)
        )
        shuffled_mapping[target_id] = {
            "description": description,
            "split": split,
            "source_sample_id": source_id,
        }

os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, "w", encoding="utf-8") as handle:
    json.dump(
        {
            "metadata": {
                "missing_mode": int(mode),
                "source": source_path,
                "strategy": "within-split seeded cyclic derangement",
                "seed": int(seed),
                "contains_test": False,
                "split_counts": {key: len(value) for key, value in groups.items()},
            },
            "mapping": shuffled_mapping,
        },
        handle,
        ensure_ascii=False,
        indent=2,
    )
print({key: len(value) for key, value in groups.items()})
PY
}

for path in "$CFG_PATH" "$DIRECT_ROOT" "$PROBE_ROOT" "$MAPPING_ROOT"; do
  [[ -e "$path" ]] || fail "缺少前置文件或目录：$path"
done

for mode in $MODE_ORDER; do
  correct_path="$MAPPING_ROOT/mode${mode}_train_valid.json"
  shuffled_path="$CONTROL_MAP_ROOT/mode${mode}_global_shuffle_train_valid.json"
  [[ -f "$correct_path" ]] || fail "缺少正确描述映射：$correct_path"
  if [[ ! -f "$shuffled_path" ]]; then
    build_global_shuffle "$correct_path" "$shuffled_path" "$mode"
  fi

  PROJECT_ROOT="$PROJECT_ROOT" CKPT_ROOT="$CKPT_ROOT" \
  PYTHON_BIN="$PYTHON_BIN" CFG_PATH="$CFG_PATH" DATASET_KEY="$DATASET_KEY" \
  RESIDUAL_ROOT="$PROBE_ROOT" WARMUP_ROOT="$DIRECT_ROOT" \
  EVAL_ROOT="$EVAL_ROOT" GPU_ID="$GPU_ID" MODE_ORDER="$mode" \
  CONTROLS="$CONTROLS" CHECKPOINT_KIND=best SPLIT=valid \
  MODEL_STAGE=imagination_probe SEPARATE_IMAGINATION=true \
  NORMAL_DESCRIPTION_PATH="$correct_path" GLOBAL_SHUFFLE_PATH="$shuffled_path" \
  SKIP_EXISTING="$SKIP_EXISTING" DRY_RUN="$DRY_RUN" \
  bash "$PROJECT_ROOT/scripts/run_mosi_gated_imagination_controls.sh"
done

if [[ "$DRY_RUN" != "1" ]]; then
  # 自动抽取三联控制的论文指标，避免从长日志手工复制时发生模式错位。
  "$PYTHON_BIN" - "$EVAL_ROOT/_controller_logs" "$EVAL_ROOT/validation_metrics.tsv" <<'PY'
import ast
import glob
import os
import re
import sys

log_root, output_path = sys.argv[1:]
name_pattern = re.compile(r"valid_best_(external|zero|global_shuffle)_mode([0-6])\.log$")
result_pattern = re.compile(r"\[valid\].*Results:\s*(\{.*\})")
fields = ["MAE", "Corr", "Non0_Acc2", "Non0_F1", "Has0_Acc2", "Has0_F1"]
rows = []
for path in sorted(glob.glob(os.path.join(log_root, "*.log"))):
    name_match = name_pattern.search(path)
    if not name_match:
        continue
    result = None
    with open(path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = result_pattern.search(line)
            if match:
                result = ast.literal_eval(match.group(1))
    if result is not None:
        rows.append([name_match.group(1), int(name_match.group(2))] + [result.get(key, "") for key in fields])

with open(output_path, "w", encoding="utf-8") as handle:
    handle.write("control\tmode\t" + "\t".join(fields) + "\n")
    for row in sorted(rows, key=lambda item: (item[1], item[0])):
        handle.write("\t".join(map(str, row)) + "\n")
print(f"已汇总 {len(rows)} 条结果：{output_path}")
PY
fi

echo "[$(date '+%F %T')] [INFO] 描述探针三联控制完成：$EVAL_ROOT"
