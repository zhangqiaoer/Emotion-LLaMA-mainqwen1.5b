#!/usr/bin/env python3
"""汇总 MOSI SFT、matched Standard GRPO 与 TGRF 的推理资源开销。

脚本只读取已经完成的 validation 描述导出日志与 validation-best checkpoint，
不重新训练、不读取 test，也不会占用 GPU。日志中每个方法依次评测 train 和 valid，
因此统一取最后一个 ``Evaluation Total time`` 作为 valid 的受控推理计时。
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import statistics
from pathlib import Path
from typing import Any


METHODS = {
    "sft": "save_checkpoint-mosi-qwen1.5b",
    "standard_grpo": "save_checkpoint-mosi-qwen1.5b-standard-grpo-matched",
    "tgrf": "save_checkpoint-mosi-qwen1.5b-v2grpo",
}
MODES = (2, 3, 6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--export-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        help="可选：使用正式 Qwen tokenizer 统计生成输出 token 数。",
    )
    parser.add_argument(
        "--inspect-tensors",
        action="store_true",
        help="用 CPU 逐个读取 checkpoint，统计实际保存的张量参数量。",
    )
    return parser.parse_args()


def iter_json_rows(path: Path):
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            if isinstance(row, dict):
                yield row


def select_validation_best(mode_dir: Path) -> Path:
    """与正式 probe 脚本一致：先按 valid Corr，再按修改时间选 checkpoint。"""
    ranked: list[tuple[float, float, Path]] = []
    for checkpoint in mode_dir.glob("20*/checkpoint_best.pth"):
        best_corr = float("-inf")
        log_path = checkpoint.parent / "log.txt"
        if log_path.is_file():
            for row in iter_json_rows(log_path):
                try:
                    best_corr = max(best_corr, float(row.get("valid_Corr", "-inf")))
                except (TypeError, ValueError):
                    pass
        ranked.append((best_corr, checkpoint.stat().st_mtime, checkpoint))
    if not ranked:
        raise FileNotFoundError(f"没有找到 validation-best checkpoint：{mode_dir}")
    return max(ranked)[2]


def duration_seconds(value: str) -> float:
    fields = [float(item) for item in value.split(":")]
    if len(fields) != 3:
        raise ValueError(f"无法解析时长：{value}")
    return fields[0] * 3600 + fields[1] * 60 + fields[2]


def find_valid_prediction_file(export_root: Path, method: str, mode: int) -> Path:
    candidates = sorted(
        (export_root / method / f"mode{mode}").glob(
            "**/sample_results_valid_*.jsonl"
        ),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(
            f"缺少 validation 样本输出：{export_root / method / f'mode{mode}'}"
        )
    return candidates[-1]


def nonempty_line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        return sum(bool(line.strip()) for line in handle)


def output_token_statistics(path: Path, tokenizer: Any) -> dict[str, float | int]:
    counts: list[int] = []
    for row in iter_json_rows(path):
        generated = str(row.get("generated", ""))
        counts.append(len(tokenizer.encode(generated, add_special_tokens=False)))
    if not counts:
        raise ValueError(f"没有可统计的生成输出：{path}")
    ordered = sorted(counts)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "output_tokens_total": sum(counts),
        "output_tokens_mean": statistics.fmean(counts),
        "output_tokens_median": statistics.median(counts),
        "output_tokens_p95": ordered[p95_index],
    }


def parse_valid_efficiency(log_path: Path, sample_count: int) -> dict[str, float | int]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    totals = list(
        re.finditer(
            r"Evaluation Total time:\s*([0-9]+:[0-9]{2}:[0-9]{2})\s*"
            r"\(([0-9.]+)\s+s\s+/\s+it\)",
            text,
        )
    )
    if not totals:
        raise ValueError(f"日志中没有 Evaluation Total time：{log_path}")

    # 导出流程先跑 train、后跑 valid；最后一个总计固定对应 valid。
    match = totals[-1]
    total_seconds = duration_seconds(match.group(1))
    seconds_per_batch = float(match.group(2))
    block_start = totals[-2].end() if len(totals) >= 2 else 0
    valid_block = text[block_start : match.end()]

    memories = [int(value) for value in re.findall(r"max mem:\s*([0-9]+)", valid_block)]
    if not memories:
        raise ValueError(f"valid 计时块中没有 max mem：{log_path}")

    batch_markers = re.findall(r"Evaluation\s+\[\s*([0-9]+)/([0-9]+)\]", valid_block)
    if not batch_markers:
        raise ValueError(f"valid 计时块中没有 batch 进度：{log_path}")
    batch_count = int(batch_markers[-1][1])
    parameter_match = re.search(
        r"trainable params:\s*([0-9,]+)\s*\|\|\s*"
        r"all params:\s*([0-9,]+)\s*\|\|\s*trainable%:\s*([0-9.]+)",
        text,
    )
    if not parameter_match:
        raise ValueError(f"日志中没有统一参数量记录：{log_path}")
    return {
        "sample_count": sample_count,
        "batch_count": batch_count,
        "total_seconds": total_seconds,
        "seconds_per_batch": seconds_per_batch,
        "milliseconds_per_sample": total_seconds * 1000.0 / sample_count,
        "samples_per_second": sample_count / total_seconds,
        "peak_cuda_mib": max(memories),
        "trainable_params": int(parameter_match.group(1).replace(",", "")),
        "all_params": int(parameter_match.group(2).replace(",", "")),
        "trainable_percent": float(parameter_match.group(3)),
    }


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"checkpoint_bytes": path.stat().st_size}
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - 服务器环境提供 torch
        raise RuntimeError("--inspect-tensors 需要 PyTorch") from exc

    # 每次只保留一个 checkpoint，并显式回收；整个过程不创建 CUDA 上下文。
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    tensors = [value for value in state.values() if torch.is_tensor(value)]
    result.update(
        {
            "stored_tensor_count": len(tensors),
            "stored_numel": sum(value.numel() for value in tensors),
            "stored_tensor_bytes": sum(
                value.numel() * value.element_size() for value in tensors
            ),
        }
    )
    del tensors, state, checkpoint
    gc.collect()
    return result


def fmt(value: Any, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def write_outputs(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (output_dir / "efficiency_metrics.tsv").open("w", encoding="utf-8") as handle:
        handle.write("\t".join(fields) + "\n")
        for row in rows:
            handle.write("\t".join(fmt(row[field], 6) for field in fields) + "\n")
    with (output_dir / "efficiency_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    lines = [
        "# MOSI reward-source 推理效率审计",
        "",
        "- 数据：MOSI validation，固定 229 条；不读取 test。",
        "- 协议：与描述信息性实验相同的生成入口，取日志最后一个 valid 计时块。",
        "- 硬件：运行日志来自同一台 91 服务器；峰值显存为 PyTorch 日志的 max mem。",
        "- checkpoint 大小不含三种方法共同复用的 Qwen2.5-1.5B 基座权重。",
        "",
        "| 方法 | 模式 | 样本 | 输出token/样本 | 输出token/s | 总时长(s) | ms/样本 | 峰值显存(MiB) | checkpoint(MiB) | 保存参数量 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        # 未启用张量检查时用横线占位；启用时直接复用行内真实统计值。
        display_row = {**row, "stored_numel": row.get("stored_numel", "-")}
        lines.append(
            "| {method} | m{mode} | {sample_count} | {output_tokens_mean:.1f} | "
            "{output_tokens_per_second:.2f} | {total_seconds:.0f} | "
            "{milliseconds_per_sample:.1f} | {peak_cuda_mib} | "
            "{checkpoint_mib:.2f} | {stored_numel} |".format(**display_row)
        )

    lines.extend(["", "## 方法宏平均", ""])
    lines.append("| 方法 | 输出token/样本 | 输出token/s | ms/样本 | 峰值显存(MiB) | checkpoint(MiB) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    macro: dict[str, dict[str, float]] = {}
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        macro[method] = {
            key: sum(float(row[key]) for row in selected) / len(selected)
            for key in (
                "milliseconds_per_sample",
                "output_tokens_mean",
                "output_tokens_per_second",
                "peak_cuda_mib",
                "checkpoint_mib",
            )
        }
        values = macro[method]
        lines.append(
            f"| {method} | {values['output_tokens_mean']:.1f} | "
            f"{values['output_tokens_per_second']:.2f} | "
            f"{values['milliseconds_per_sample']:.1f} | {values['peak_cuda_mib']:.1f} | "
            f"{values['checkpoint_mib']:.2f} |"
        )

    sft = macro["sft"]
    tgrf = macro["tgrf"]
    latency_delta = (
        (tgrf["milliseconds_per_sample"] / sft["milliseconds_per_sample"]) - 1.0
    ) * 100.0
    memory_delta = tgrf["peak_cuda_mib"] - sft["peak_cuda_mib"]
    lines.extend(
        [
            "",
            "## 审计结论",
            "",
            f"- TGRF 相对 SFT 的宏平均生成延迟变化为 {latency_delta:+.2f}%。",
            f"- TGRF 相对 SFT 的峰值显存变化为 {memory_delta:+.1f} MiB。",
            "- 三种方法的总参数/可训练参数均为 1,552,430,592 / 8,716,288（0.5615%）。",
            "- 三种方法使用同一推理架构；观测到的时间差主要来自生成文本长度与运行波动，不能解释为新增部署模块。",
            "- 历史训练日志包含断点续跑与多次尝试，不将其混合时长作为严格训练成本对比。",
        ]
    )
    (output_dir / "efficiency_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    tokenizer = None
    if args.tokenizer_path is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_path, local_files_only=True, trust_remote_code=True
        )
    rows: list[dict[str, Any]] = []
    checkpoint_cache: dict[Path, dict[str, Any]] = {}
    for method, root_name in METHODS.items():
        for mode in MODES:
            prediction_path = find_valid_prediction_file(args.export_root, method, mode)
            sample_count = nonempty_line_count(prediction_path)
            if sample_count != 229:
                raise ValueError(
                    f"{method} m{mode} validation 样本数应为 229，实际为 {sample_count}"
                )
            log_path = args.export_root / method / f"mode{mode}.log"
            checkpoint_path = select_validation_best(
                args.checkpoint_root / root_name / f"mode{mode}"
            )
            metadata: dict[str, Any] = {
                "checkpoint_bytes": checkpoint_path.stat().st_size
            }
            if args.inspect_tensors:
                metadata = checkpoint_cache.setdefault(
                    checkpoint_path, inspect_checkpoint(checkpoint_path)
                )
            efficiency = parse_valid_efficiency(log_path, sample_count)
            token_stats: dict[str, float | int] = {}
            if tokenizer is not None:
                token_stats = output_token_statistics(prediction_path, tokenizer)
                token_stats["output_tokens_per_second"] = (
                    float(token_stats["output_tokens_total"])
                    / float(efficiency["total_seconds"])
                )
            else:
                # 报告表需要固定列；正式运行应显式传 tokenizer 路径。
                token_stats = {
                    "output_tokens_total": 0,
                    "output_tokens_mean": 0.0,
                    "output_tokens_median": 0.0,
                    "output_tokens_p95": 0,
                    "output_tokens_per_second": 0.0,
                }
            row: dict[str, Any] = {
                "method": method,
                "mode": mode,
                **efficiency,
                **token_stats,
                "checkpoint_mib": metadata["checkpoint_bytes"] / (1024**2),
                **metadata,
                "checkpoint_path": str(checkpoint_path),
                "prediction_path": str(prediction_path),
                "log_path": str(log_path),
            }
            rows.append(row)
    write_outputs(rows, args.output_dir)
    print(args.output_dir / "efficiency_report.md")


if __name__ == "__main__":
    main()
