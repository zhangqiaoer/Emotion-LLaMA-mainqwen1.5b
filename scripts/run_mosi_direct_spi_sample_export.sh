#!/usr/bin/env bash
set -Eeuo pipefail

# 重新评测 MOSI Direct 与正式 SPI-TGRF，并按 sample_id 导出成对预测。
#
# 这批 test 结果只用于误差分析、案例图和证明 imagination 的有效性，
# 不能作为 gated residual 的训练数据，避免 test leakage。
#
# 常用命令：
#   GPU_ID=3 MODE_ORDER="6 2 3" bash scripts/run_mosi_direct_spi_sample_export.sh
#   DRY_RUN=1 MODE_ORDER="6 2 3" bash scripts/run_mosi_direct_spi_sample_export.sh

PROJECT_ROOT="${PROJECT_ROOT:-/home/zy/mywork/Emotion-LLaMA-mainqwen}"
CKPT_ROOT="${CKPT_ROOT:-/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-/home/zy/anaconda3/envs/qwensth/bin/python}"
GPU_ID="${GPU_ID:-3}"
MODE_ORDER="${MODE_ORDER:-2 3 6}"
EVAL_ROOT="${EVAL_ROOT:-$CKPT_ROOT/paper_sample_export}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MIN_FREE_MB="${MIN_FREE_MB:-8000}"
DRY_RUN="${DRY_RUN:-0}"

info() { echo "[$(date '+%F %T')] [INFO] $*"; }
fail() { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

[[ -f "$PROJECT_ROOT/scripts/run_paper_test_eval.sh" ]] \
  || fail "缺少主评测脚本：$PROJECT_ROOT/scripts/run_paper_test_eval.sh"

# 复用论文主评测脚本已经验证过的配置映射、validation-best checkpoint
# 选择逻辑和 test split 设置，避免出现两套评测口径。
DATASETS="mosi" \
METHODS="direct tgrf" \
MODES="$MODE_ORDER" \
GPU_ID="$GPU_ID" \
PROJECT_ROOT="$PROJECT_ROOT" \
CKPT_ROOT="$CKPT_ROOT" \
PYTHON_BIN="$PYTHON_BIN" \
EVAL_ROOT="$EVAL_ROOT" \
SKIP_EXISTING="$SKIP_EXISTING" \
MIN_FREE_MB="$MIN_FREE_MB" \
DRY_RUN="$DRY_RUN" \
bash "$PROJECT_ROOT/scripts/run_paper_test_eval.sh"

if [[ "$DRY_RUN" == "1" ]]; then
  info "DRY_RUN 完成；未生成样本级文件。"
  exit 0
fi

# 对齐 Direct 与 SPI-TGRF 的结果，并计算逐样本误差改善。
EVAL_ROOT="$EVAL_ROOT" MODE_ORDER="$MODE_ORDER" "$PYTHON_BIN" - <<'PY'
import csv
import glob
import json
import os

import numpy as np

root = os.environ["EVAL_ROOT"]
modes = [int(value) for value in os.environ["MODE_ORDER"].split()]
paired_root = os.path.join(root, "paired")
os.makedirs(paired_root, exist_ok=True)


def latest_prediction_file(method, mode):
    pattern = os.path.join(
        root,
        "mosi",
        method,
        f"mode{mode}",
        "**",
        "sample_results_test_*.jsonl",
    )
    candidates = glob.glob(pattern, recursive=True)
    if not candidates:
        raise FileNotFoundError(
            f"找不到 {method} / mode{mode} 的 sample_results_test JSONL"
        )
    return max(candidates, key=os.path.getmtime)


def load_by_id(path):
    records = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row.get("sample_id")
            if sample_id in (None, ""):
                raise ValueError(f"{path}:{line_number} 缺少 sample_id")
            sample_id = str(sample_id)
            if sample_id in records:
                raise ValueError(f"{path} 中 sample_id 重复：{sample_id}")
            records[sample_id] = row
    return records


summary_rows = []
for mode in modes:
    direct_path = latest_prediction_file("direct", mode)
    spi_path = latest_prediction_file("tgrf", mode)
    direct = load_by_id(direct_path)
    spi = load_by_id(spi_path)

    if set(direct) != set(spi):
        only_direct = sorted(set(direct) - set(spi))[:5]
        only_spi = sorted(set(spi) - set(direct))[:5]
        raise ValueError(
            f"mode{mode} 样本集合不一致；"
            f"仅 Direct={only_direct}，仅 SPI={only_spi}"
        )

    paired_rows = []
    for sample_id in sorted(direct):
        direct_row = direct[sample_id]
        spi_row = spi[sample_id]
        gt = float(direct_row["sent_gt"])
        spi_gt = float(spi_row["sent_gt"])
        if not np.isclose(gt, spi_gt):
            raise ValueError(
                f"mode{mode} / {sample_id} 标签不一致：{gt} vs {spi_gt}"
            )

        direct_pred = float(direct_row["sent_pred"])
        spi_pred = float(spi_row["sent_pred"])
        direct_error = abs(direct_pred - gt)
        spi_error = abs(spi_pred - gt)
        paired_rows.append(
            {
                "sample_id": sample_id,
                "missing_mode": mode,
                "sent_gt": gt,
                "direct_sent_pred": direct_pred,
                "spi_sent_pred": spi_pred,
                "direct_head_pred": direct_row.get("sent_head_pred"),
                "spi_head_pred": spi_row.get("sent_head_pred"),
                "direct_abs_error": direct_error,
                "spi_abs_error": spi_error,
                "spi_error_reduction": direct_error - spi_error,
                "direct_parse_success": direct_row.get("parse_success"),
                "spi_parse_success": spi_row.get("parse_success"),
                "direct_generated": direct_row.get("generated", ""),
                "spi_generated": spi_row.get("generated", ""),
            }
        )

    jsonl_path = os.path.join(paired_root, f"mode{mode}_paired_predictions.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as handle:
        for row in paired_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    tsv_path = os.path.join(paired_root, f"mode{mode}_paired_predictions.tsv")
    with open(tsv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(paired_rows[0]), delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(paired_rows)

    y_true = np.asarray([row["sent_gt"] for row in paired_rows], dtype=np.float32)
    y_direct = np.asarray(
        [row["direct_sent_pred"] for row in paired_rows], dtype=np.float32
    )
    y_spi = np.asarray(
        [row["spi_sent_pred"] for row in paired_rows], dtype=np.float32
    )
    direct_error = np.abs(y_direct - y_true)
    spi_error = np.abs(y_spi - y_true)
    nonzero = y_true != 0
    direct_sign_correct = (y_direct[nonzero] > 0) == (y_true[nonzero] > 0)
    spi_sign_correct = (y_spi[nonzero] > 0) == (y_true[nonzero] > 0)

    summary_rows.append(
        {
            "mode": mode,
            "samples": len(paired_rows),
            "direct_MAE": round(float(direct_error.mean()), 6),
            "spi_MAE": round(float(spi_error.mean()), 6),
            "direct_Corr": round(float(np.corrcoef(y_direct, y_true)[0, 1]), 6),
            "spi_Corr": round(float(np.corrcoef(y_spi, y_true)[0, 1]), 6),
            "spi_win_rate": round(float(np.mean(spi_error < direct_error)), 6),
            "tie_rate": round(float(np.mean(spi_error == direct_error)), 6),
            "spi_hurt_rate": round(float(np.mean(spi_error > direct_error)), 6),
            "sign_corrected_count": int(
                np.sum(np.logical_and(~direct_sign_correct, spi_sign_correct))
            ),
            "sign_harmed_count": int(
                np.sum(np.logical_and(direct_sign_correct, ~spi_sign_correct))
            ),
            "direct_file": direct_path,
            "spi_file": spi_path,
        }
    )

summary_path = os.path.join(paired_root, "pair_summary.tsv")
with open(summary_path, "w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle, fieldnames=list(summary_rows[0]), delimiter="\t"
    )
    writer.writeheader()
    writer.writerows(summary_rows)

print(f"已完成 {len(summary_rows)} 个 missing mode 的逐样本配对：{summary_path}")
PY

info "样本级配对导出完成：$EVAL_ROOT/paired"
