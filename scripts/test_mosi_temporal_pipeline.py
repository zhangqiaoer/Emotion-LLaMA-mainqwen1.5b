#!/usr/bin/env python3
"""CPU 单测：变长 collate、时序重采样及描述 masked mean。"""

import json
import tempfile

import torch

from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset
from minigpt4.models.minigpt_base import (
    MiniGPTBase,
    TemporalResampler,
    apply_temporal_span_mask,
)


def main():
    rows = [
        {
            "id": "a",
            "utterance": "first",
            "audio_description": "quiet voice",
            "video_description": "neutral face",
            "label": {"sentiment_score": -1.0},
        },
        {
            "id": "b",
            "utterance": "second",
            "audio_description": "loud voice",
            "video_description": "smiling face",
            "label": {"sentiment_score": 1.0},
        },
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".json") as handle:
        json.dump(rows, handle)
        handle.flush()
        dataset = MOSIImaginationDataset(
            handle.name,
            missing_mode=3,
            include_sentiment_in_answer=False,
            use_dynamic_spi_prompt=True,
            preserve_temporal_features=True,
        )
        samples = [dataset[0], dataset[1]]
        samples[0]["audio_feature"] = torch.randn(5, 1024)
        samples[1]["audio_feature"] = torch.randn(8, 1024)
        samples[0]["vision_feature"] = torch.randn(3, 1024)
        samples[1]["vision_feature"] = torch.randn(6, 1024)
        batch = dataset.collater(samples)

    assert batch["audio_feature"].shape == (2, 8, 1024)
    assert batch["vision_feature"].shape == (2, 6, 1024)
    assert batch["audio_attn_mask"].sum(dim=1).tolist() == [5, 8]
    assert batch["vision_attn_mask"].sum(dim=1).tolist() == [3, 6]

    resampler = TemporalResampler(
        input_dim=1024, hidden_size=48, num_tokens=4, num_heads=8, dropout=0.0
    )
    tokens = resampler(batch["audio_feature"], batch["audio_attn_mask"])
    assert tokens.shape == (2, 4, 48)
    assert torch.isfinite(tokens).all()

    masked_features, masked_attn = apply_temporal_span_mask(
        batch["vision_feature"],
        batch["vision_attn_mask"],
        missing_ratio=0.5,
        span_count=2,
        randomize=False,
    )
    assert masked_attn.sum(dim=1).tolist() == [1, 3]
    removed = batch["vision_attn_mask"].bool() & ~masked_attn
    assert torch.equal(
        masked_features[removed], torch.zeros_like(masked_features[removed])
    )
    partial_tokens = resampler(masked_features, masked_attn)
    assert partial_tokens.shape == (2, 4, 48)
    assert torch.isfinite(partial_tokens).all()

    hidden = torch.arange(2 * 6 * 3, dtype=torch.float32).reshape(2, 6, 3)
    targets = torch.tensor(
        [[-100, -100, 10, 11, 99, -100], [-100, 20, 21, 99, -100, -100]]
    )
    pooled = MiniGPTBase._masked_mean(
        hidden, targets.ne(-100) & targets.ne(99)
    )
    assert torch.equal(pooled[0], hidden[0, 2:4].mean(dim=0))
    assert torch.equal(pooled[1], hidden[1, 1:3].mean(dim=0))
    print("MOSI temporal pipeline smoke test passed")


if __name__ == "__main__":
    main()
