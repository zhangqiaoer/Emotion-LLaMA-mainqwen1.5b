"""用冻结 Direct regression head 离线导出 MOSI observed-only 分数。"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

# 允许从 scripts/ 直接执行，不依赖外部 PYTHONPATH。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def metrics(rows):
    import numpy as np

    truth = np.asarray([row["label"] for row in rows], dtype=np.float64)
    pred = np.asarray([row["prediction"] for row in rows], dtype=np.float64)
    return {
        "n_samples": len(rows),
        "MAE": float(np.abs(pred - truth).mean()),
        "Corr": float(np.corrcoef(pred, truth)[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0,
                        help="每个 split 最多导出样本数；0 表示全量")
    args = parser.parse_args()

    import unsloth  # noqa: F401
    import torch
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset
    from minigpt4.models.minigpt_v2 import MiniGPTv2

    checkpoint = Path(args.checkpoint).resolve(strict=True)
    output = Path(args.output_dir).resolve()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = saved["config"]
    model_cfg = OmegaConf.create(config["model"])
    # 避免初始化时再加载旧 Direct checkpoint；下方统一加载当前权重。
    model_cfg.ckpt = ""
    for name in ("base_ckpt", "relation_ckpt"):
        if name in model_cfg:
            model_cfg[name] = ""
    model = MiniGPTv2.from_config(model_cfg)
    incompatible = model.load_state_dict(saved["model"], strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"observed scorer 存在未识别权重：{incompatible.unexpected_keys[:8]}")
    model = model.cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    info = config["datasets"]["mosi_imagination"]["build_info"]
    all_scores, split_metrics = {}, {}
    for split in ("train", "valid", "test"):
        dataset = MOSIImaginationDataset(
            jsonl_path=info[f"{split}_jsonl"], missing_mode=args.mode,
            audio_feat_dir=info[f"{split}_audio_feat_dir"],
            vision_feat_dir=info[f"{split}_vision_feat_dir"],
            include_sentiment_in_answer=False,
        )
        loader = DataLoader(
            dataset, batch_size=1, shuffle=False, collate_fn=dataset.collater,
            num_workers=0,
        )
        rows = []
        for row_index, sample in enumerate(loader):
            if args.limit and row_index >= args.limit:
                break
            sample = {
                key: value.cuda() if torch.is_tensor(value) else value
                for key, value in sample.items()
            }
            # direct_pred 只依赖 condition_mask 中的已观测输入；占位描述
            # 只用于满足通用接口，不进入 direct head。
            prediction = model.predict_gated_sentiment(
                sample, ["[Visual Description]: unavailable"]
            )["direct_pred"][0]
            if not torch.isfinite(prediction):
                raise FloatingPointError("observed-only scorer 返回非有限值")
            sample_id = str(sample["sample_id"][0])
            row = {
                "prediction": float(prediction),
                "label": float(sample["sentiment"][0]),
                "split": split,
            }
            if sample_id in all_scores:
                raise KeyError(f"重复 sample_id={sample_id}")
            all_scores[sample_id] = row
            rows.append(row)
        split_metrics[split] = metrics(rows)
        write_json(output / f"{split}_metrics.json", split_metrics[split])
    write_json(output / "all_scores.json", all_scores)
    write_json(output / "summary.json", {
        "checkpoint": str(checkpoint), "mode": args.mode,
        "splits": split_metrics, "n_total": len(all_scores),
    })


if __name__ == "__main__":
    main()
