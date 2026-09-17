#!/usr/bin/env python3
"""不加载大模型，快速检查 MOSI 新 Prompt 与模式编号。"""

import json
import tempfile

import torch

from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset


EXPECTED = {
    0: (["text", "audio", "vision"], ["text", "audio", "vision"]),
    1: (["audio", "vision"], ["text"]),
    2: (["text", "vision"], ["audio"]),
    3: (["text", "audio"], ["vision"]),
    4: (["vision"], ["text", "audio"]),
    5: (["audio"], ["text", "vision"]),
    6: (["text"], ["audio", "vision"]),
}


def main():
    sample = {
        "id": "spi-smoke",
        "utterance": "A unique utterance",
        "audio_description": "A unique vocal description",
        "video_description": "A unique visual description",
        "label": {"sentiment_score": -1.25},
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json") as handle:
        json.dump([sample], handle)
        handle.flush()
        for mode, (visible, target) in EXPECTED.items():
            dataset = MOSIImaginationDataset(
                handle.name,
                missing_mode=mode,
                include_sentiment_in_answer=False,
                use_dynamic_spi_prompt=True,
            )
            item = dataset[0]
            assert dataset.mode_cfg == {"visible": visible, "target": target}
            assert "[Sentiment Score]" not in item["answer"]
            assert "Missing Modalities:" in item["instruction_input"]
            assert torch.is_tensor(item["audio_feature"])
            assert torch.is_tensor(item["vision_feature"])

    print("MOSI SPI-SFT prompt/mode smoke test passed for m0-m6")


if __name__ == "__main__":
    main()
