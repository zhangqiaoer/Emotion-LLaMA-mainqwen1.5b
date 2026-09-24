import torch

from minigpt4.tasks.trajectory_grpo import progress_rewards, sentiment_task_rewards
from minigpt4.tasks.trajectory_protocol import (
    _compact_modality_description, _compact_words, build_cold_start_target,
    extract_description, extract_trajectory_descriptions,
)


def sample():
    return {
        "raw_utterance": ["I really dislike it."],
        "audio_description": ["The voice is quiet and tense."],
        "vision_description": ["The person lowers the brows."],
        "gt_description_answer": ["[Visual Description]: The person lowers the brows."],
        "sentiment": torch.tensor([-1.6]),
    }


def test_cold_start_target_is_strict_and_scored():
    target = build_cold_start_target(sample(), 3)
    assert extract_description(target, 3, "trajectory") is not None
    hypothesis, final = extract_trajectory_descriptions(target, 3, strict=True)
    assert hypothesis is not None and final is not None
    assert "Sentiment Score" not in target


def test_single_route_has_no_trajectory_scaffolding():
    target = build_cold_start_target(sample(), 3, "single")
    assert target.startswith("[Visual Description]:")
    assert "<step" not in target and "hypothesis_description" not in target
    assert extract_description(target, 3, "single") == target


def test_task_reward_prefers_closer_correct_polarity_prediction():
    distance, polarity, intensity = sentiment_task_rewards(
        [-1.5, 0.2, None], -1.6, torch.device("cpu")
    )
    assert distance[0] > distance[1]
    assert polarity.tolist() == [1.0, 0.0, 0.0]
    assert intensity[0] > intensity[1]


def test_progress_rewards_each_transition():
    reward = progress_rewards(
        [-0.2, -1.5, None],
        [-1.0, -1.0, None],
        [-1.5, -0.2, None],
        -1.6,
        torch.device("cpu"),
    )
    assert reward[0] > 0
    assert reward[1] < 0
    assert reward[2] == 0


def test_compaction_removes_repetition_without_dropping_structure():
    audio = (
        "The voice is breathy and low. The voice is breathy and low. "
        "The speech is rapid and strained."
    )
    compact = _compact_words(audio, 20)
    assert compact.count("breathy and low") == 1
    visual = _compact_modality_description(
        "[Visual Description]: The person shows facial actions such as "
        "dimpling, dimpling, brow lowering and eyelid tightening."
    )
    assert visual.startswith("[Visual Description]:")
    assert visual.count("dimpling") == 1
    assert "brow lowering" in visual and "eyelid tightening" in visual


def test_cold_start_target_stays_within_response_budget():
    long_sample = sample()
    long_sample["audio_description"] = [
        "The voice is breathy and low. " * 80
    ]
    target = build_cold_start_target(long_sample, 3)
    assert len(target.split()) < 220
    assert extract_description(target, 3, "trajectory") is not None
