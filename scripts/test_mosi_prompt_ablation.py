#!/usr/bin/env python3
"""CPU 单测：m2/m3 只输入可见描述，Target 只包含缺失模态。"""

import json
import os
import sys
import tempfile

# 允许从 scripts/ 目录直接执行单测。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset


def build(mode, variant="full_aligned"):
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
        use_aligned_observed_evidence_prompt=(variant == "full_aligned"),
        prompt_ablation_variant=variant,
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

    # 单变量实验 1：旧 Prompt 和旧追加路径不出现显式 marker。
    legacy = build(3, "legacy_append")
    assert "<AudioFeatureHere>" not in legacy["instruction_input"]
    assert "<VisionMissingHere>" not in legacy["instruction_input"]
    assert "[Observed Audio Description]" not in legacy["instruction_input"]

    # 单变量实验 2：只移动 token，Prompt 其余文字保持旧版结构。
    placeholder = build(3, "placeholder_only")
    assert "### INSTRUCTION:" in placeholder["instruction_input"]
    assert "<AudioFeatureHere>" in placeholder["instruction_input"]
    assert "<VisionMissingHere>" in placeholder["instruction_input"]
    assert "The voice is restrained" not in placeholder["instruction_input"]

    # 单变量实验 3：在实验 2 基础上只增加已观测音频描述。
    with_description = build(3, "placeholder_with_description")
    assert "<AudioFeatureHere>" in with_description["instruction_input"]
    assert "<VisionMissingHere>" in with_description["instruction_input"]
    assert "[Observed Audio Description]: The voice is restrained" in (
        with_description["instruction_input"]
    )
    print("MOSI aligned observed-evidence prompt test passed")


if __name__ == "__main__":
    main()
