#!/usr/bin/env python3
"""CPU 单测：m2/m3 只输入可见描述，Target 只包含缺失模态。"""

import json
import tempfile

from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset


def build(mode):
    row = {
        "id": "sample",
        "utterance": "The first one was much better.",
        "audio_description": "The voice is restrained and critical.",
        "video_description": "The face shows lowered brows.",
        "label": {"sentiment_score": -0.8},
    }
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump([row], handle)
    handle.close()
    dataset = MOSIImaginationDataset(
        handle.name,
        missing_mode=mode,
        include_sentiment_in_answer=False,
        use_dynamic_spi_prompt=True,
        preserve_temporal_features=True,
        use_aligned_observed_evidence_prompt=True,
    )
    return dataset[0]


def main():
    m2 = build(2)
    assert "<VisionFeatureHere>" in m2["instruction_input"]
    assert "<AudioMissingHere>" in m2["instruction_input"]
    assert "The face shows lowered brows." in m2["instruction_input"]
    assert "The voice is restrained" not in m2["instruction_input"]
    assert m2["answer"].startswith("[Audio Description]")
    assert "[Visual Description]" not in m2["answer"]

    m3 = build(3)
    assert "<AudioFeatureHere>" in m3["instruction_input"]
    assert "<VisionMissingHere>" in m3["instruction_input"]
    assert "The voice is restrained" in m3["instruction_input"]
    assert "The face shows lowered brows." not in m3["instruction_input"]
    assert m3["answer"].startswith("[Visual Description]")
    assert "[Audio Description]" not in m3["answer"]
    print("MOSI aligned observed-evidence prompt test passed")


if __name__ == "__main__":
    main()
