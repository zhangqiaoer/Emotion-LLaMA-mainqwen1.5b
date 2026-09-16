"""检查MELD验证生成是否真正打通结构化情绪字段。"""
import argparse
import json
from pathlib import Path


def best_valid_rate(files):
    best_rate = -1.0
    best_file = None
    for path in files:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if not rows:
            raise ValueError(f"空验证文件: {path}")
        valid_rate = sum(int(row.get("emos_pred", -1)) >= 0 for row in rows) / len(rows)
        if valid_rate > best_rate:
            best_rate, best_file = valid_rate, path
    return best_rate, best_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--min-valid-rate", type=float, default=0.01)
    args = parser.parse_args()
    files = sorted(Path(args.run_dir).glob("**/sample_results_valid_epoch*.jsonl"))
    if not files:
        raise SystemExit("未找到逐样本验证结果")

    try:
        best_rate, best_file = best_valid_rate(files)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    print(f"MELD generation audit: best_valid_rate={best_rate:.6f}, file={best_file}")
    if best_rate < args.min_valid_rate:
        raise SystemExit(
            f"合法情绪输出率 {best_rate:.6f} 低于阈值 {args.min_valid_rate:.6f}"
        )


if __name__ == "__main__":
    main()
