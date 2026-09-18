#!/usr/bin/env python3
"""CPU 单测：回归头任务奖励、纯描述清洗和组相对优势。"""

import torch

from minigpt4.tasks.mosi_tgrf_head import MOSITGRFHeadTask


def main():
    task = MOSITGRFHeadTask()
    task.grpo_num_generations = 4
    task.grpo_reward_scale = 1.0
    task.grpo_length_bonus = 0.02
    task.grpo_similarity_scale = 0.2
    task.grpo_similarity_min_tokens = 3
    task.grpo_use_length_reward = True
    task.grpo_use_similarity_reward = True

    gt = "[Audio Description]: calm and steady speaking voice"
    generated_groups = [
        ["[Audio Description]: calm and steady speaking voice\n[Sentiment Score]: 1.0"],
        ["[Audio Description]: calm steady voice with a gentle tone"],
        ["[Audio Description]: tense hurried and very loud speaking voice"],
        ["short"],
    ]
    generated_groups = [
        [task._description_only(group[0])] for group in generated_groups
    ]
    samples = {"answer": [gt], "sentiment": torch.tensor([1.0])}
    scores = torch.tensor([[1.0, 0.7, -1.0, 2.0]])

    rewards, parts = task._build_head_rewards(
        generated_groups, samples, scores
    )
    assert rewards.shape == (1, 4)
    assert "[Sentiment Score]" not in generated_groups[0][0]
    assert torch.isclose(parts["sentiment"][0, 0], torch.tensor(0.0))
    assert parts["semantic"][0, 0] > parts["semantic"][0, 2]
    assert torch.isclose(parts["length"][0, 3], torch.tensor(-0.02))
    advantages = task._normalize_group_rewards(rewards)
    assert torch.allclose(advantages.mean(dim=1), torch.zeros(1), atol=1e-6)
    assert torch.allclose(
        advantages.std(dim=1, unbiased=False), torch.ones(1), atol=1e-5
    )
    print("MOSI TGRF-Head reward test passed")


if __name__ == "__main__":
    main()
