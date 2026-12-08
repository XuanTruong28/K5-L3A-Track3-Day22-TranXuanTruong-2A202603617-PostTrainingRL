"""Bonus S4: Dr. GRPO objective variant (Liu et al. 2025, slide 66).

Two modifications over standard GRPO:
1. Remove std normalization in group advantage (A_i = r_i - mean_g) to eliminate
   question-level difficulty bias when sigma_q is small.
2. Replace per-completion length normalization (1 / L_i) with a fixed constant
   denominator (1 / max_completion_length) averaged across completions in the batch,
   eliminating response-length bias.
"""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Return unnormalized group-centered advantages (r_i - mean_g)."""
    if not isinstance(rewards, list) or any(not _is_finite(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if not _is_int(G) or G <= 0 or len(rewards) % G != 0:
        raise ValueError("G must be a positive int dividing len(rewards)")
    advs: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start:start + G]]
        mean_g = sum(group) / G
        advs.extend(r - mean_g for r in group)
    return advs


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]],
                           max_completion_length: int) -> float:
    """Aggregate masked token losses using constant denominator (N * max_completion_length)."""
    if not _is_int(max_completion_length) or max_completion_length <= 0:
        raise ValueError("max_completion_length must be a positive int")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")
    if not per_token:
        return 0.0

    total = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Each row of per_token and mask must have equal length")
        for l_val, m_val in zip(row_loss, row_mask):
            if not _is_finite(l_val) or not _is_int(m_val) or m_val not in (0, 1):
                raise ValueError("Invalid token loss or mask value")
            if m_val == 1:
                total += float(l_val)
    return float(total / (len(per_token) * max_completion_length))
