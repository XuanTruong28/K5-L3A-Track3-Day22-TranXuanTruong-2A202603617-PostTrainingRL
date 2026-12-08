"""Hand-worked tests for Bonus S4 (Dr. GRPO vs GRPO and DAPO)."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo_objective import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_removes_difficulty_bias():
    # Group 1 (medium): [1, 0, 0, 1] -> mean=0.5, sample std=0.57735
    # Group 2 (hard):   [1, 0, 0, 0] -> mean=0.25, sample std=0.5
    # Standard GRPO divides by std_g, giving the single correct sample in Group 2
    # a larger advantage (+1.4997) than correct samples in Group 1 (+0.8659).
    # Dr. GRPO keeps raw centered rewards: +0.5 vs +0.75 without dividing by std_g.
    rewards = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    grpo_adv, _ = group_advantages(rewards, G=4, scale="group")
    dr_adv = dr_grpo_advantages(rewards, G=4)

    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5, 0.75, -0.25, -0.25, -0.25])
    assert dr_adv == pytest.approx(group_advantages(rewards, G=4, scale="none")[0])
    # Ratio of max advantage (hard / medium) is smaller in Dr. GRPO than in std-normalized GRPO
    assert (dr_adv[4] / dr_adv[0]) < (grpo_adv[4] / grpo_adv[0])


def test_dr_grpo_removes_length_bias_hand_worked():
    # Two completions: short (1 token, loss -1.0) and long (3 tokens, loss +1.0 each), max_len = 4.
    # - GRPO: mean([-1.0/1, (1+1+1)/3]) = mean([-1.0, +1.0]) = 0.0 (short token has 3x weight!)
    # - DAPO: (-1 + 1 + 1 + 1) / (1 + 3) = +2 / 4 = +0.5 (equal weight per kept token)
    # - Dr. GRPO (max_len=4): (-1 + 1 + 1 + 1) / (2 * 4) = +2 / 8 = +0.25 (constant denominator)
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]

    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_completion_length=4) == pytest.approx(0.25)


def test_dr_grpo_respects_mask_and_empty():
    assert dr_grpo_aggregate_loss([[2.0, 100.0], [4.0]], [[1, 0], [1]], max_completion_length=4) == pytest.approx(6.0 / 8.0)
    assert dr_grpo_aggregate_loss([], [], max_completion_length=4) == 0.0
