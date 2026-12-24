"""Unit tests for the GRPO-style objective helpers (CPU, no model needed)."""

import torch

from minigpt4.tasks.trajectory_grpo import (
    clipped_objective,
    group_advantages,
    progress_rewards,
    sentiment_task_rewards,
)


def test_group_advantages_are_zero_mean_unit_std():
    # group_advantages normalizes one group (1-D vector) at a time.
    advantages = group_advantages(torch.tensor([1.0, 2.0, 3.0]))
    assert abs(advantages.mean().item()) < 1e-5
    assert abs(advantages.std(unbiased=False).item() - 1.0) < 1e-4
    # Degenerate group (zero variance) must stay finite and become zero.
    degenerate = group_advantages(torch.tensor([0.5, 0.5, 0.5]))
    assert torch.allclose(degenerate, torch.zeros(3), atol=1e-6)


def test_clipped_objective_prefers_positive_advantage_when_ratio_increases():
    old = torch.log(torch.tensor([0.5, 0.5]))
    ref = torch.log(torch.tensor([0.5, 0.5]))
    new_up = torch.log(torch.tensor([0.6, 0.6]))
    new_down = torch.log(torch.tensor([0.4, 0.4]))
    advantage = torch.tensor(1.0)

    loss_up, stats_up = clipped_objective(new_up, old, ref, advantage, clip=0.2, beta=0.0)
    loss_down, _ = clipped_objective(new_down, old, ref, advantage, clip=0.2, beta=0.0)
    assert loss_up < loss_down
    assert "kl" in stats_up and "clip_fraction" in stats_up


def test_clipped_objective_penalizes_ratio_outside_clip_range():
    old = torch.log(torch.tensor([0.5, 0.5]))
    ref = old.clone()
    far = torch.log(torch.tensor([0.9, 0.9]))  # ratio = 1.8 > 1.2
    clipped, stats = clipped_objective(far, old, ref, torch.tensor(1.0), clip=0.2, beta=0.0)
    assert stats["clip_fraction"] == 1.0
    # Loss saturates at -(1+eps) * A when ratio exceeds the upper clip bound.
    assert torch.allclose(clipped, torch.tensor(-1.2), atol=1e-5)


def test_sentiment_task_rewards_align_with_mae():
    distance, polarity, intensity = sentiment_task_rewards(
        [-1.5, 0.2, None], -1.6, torch.device("cpu")
    )
    assert distance[0] > distance[1]
    assert polarity.tolist() == [1.0, 0.0, 0.0]
    assert intensity[0] > intensity[1]
    assert distance[2].item() == 0.0


def test_progress_rewards_positive_when_error_decreases():
    reward = progress_rewards(
        [-0.5, -1.5, None],
        [-1.0, -1.5, None],
        [-1.5, -1.5, None],
        -1.6,
        torch.device("cpu"),
    )
    assert reward[0] > 0
    assert reward[2].item() == 0.0
