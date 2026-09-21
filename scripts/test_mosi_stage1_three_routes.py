#!/usr/bin/env python3
"""验证 m2/m3 三条路线的语言 Target 严格互斥。"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset


def sample(mode, target_type):
    row = [{
        "id": "route-test",
        "utterance": "I really dislike it.",
        "audio_description": "The voice sounds tense and negative.",
        "video_description": "The person lowers the brows and presses the lips.",
        "label": {"sentiment_score": -1.6},
    }]
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(row, handle)
    handle.close()
    return MOSIImaginationDataset(
        handle.name,
        missing_mode=mode,
        include_sentiment_in_answer=False,
        use_dynamic_spi_prompt=True,
        preserve_temporal_features=True,
        generation_target_type=target_type,
    )[0]


def main():
    for mode, field in ((2, "[Audio Description]"), (3, "[Visual Description]")):
        description = sample(mode, "description_only")["answer"]
        direct = sample(mode, "score_only")["answer"]
        joint = sample(mode, "description_score")["answer"]
        assert field in description and "[Sentiment Score]" not in description
        assert direct == "[Sentiment Score]: -1.6" and field not in direct
        assert field in joint and "[Sentiment Score]: -1.6" in joint
    print("MOSI stage-1 three-route targets passed")


if __name__ == "__main__":
    main()
