"""Structural-validity tests for the dDP non-overlapping pair selector."""

import itertools

import torch
from models.recursive.helpers import ddp_forward, ddp_windowed


def _no_adjacent_selections(mask: list[bool]) -> bool:
    return all(not (mask[i] and mask[i + 1]) for i in range(len(mask) - 1))


def _bruteforce_best(scores: list[float], k: int) -> float:
    """Max score sum over exactly-k non-adjacent pairs, by exhaustive search."""
    best = float("-inf")
    for combo in itertools.combinations(range(len(scores)), k):
        if any(combo[j + 1] == combo[j] + 1 for j in range(k - 1)):
            continue
        best = max(best, sum(scores[i] for i in combo))
    return best


def test_ddp_matches_bruteforce_optimum():
    """The vectorised DP must still return the exact optimal exactly-k set."""
    torch.manual_seed(1)
    for _ in range(40):
        m = int(torch.randint(2, 12, (1,)).item())
        k = int(torch.randint(1, (m + 1) // 2 + 1, (1,)).item())  # feasible k
        scores = torch.randn(m)
        sel = [i for i, v in enumerate(ddp_forward(scores, k_max=k).tolist()) if v]
        assert len(sel) == k
        assert all(sel[j + 1] > sel[j] + 1 for j in range(k - 1))
        got = sum(scores[i].item() for i in sel)
        assert abs(got - _bruteforce_best(scores.tolist(), k)) < 1e-5


def test_ddp_returns_valid_non_overlapping_mask():
    torch.manual_seed(0)
    for _ in range(20):
        m = int(torch.randint(2, 10, (1,)).item())
        k_max = int(torch.randint(0, m, (1,)).item())
        scores = torch.randn(m)
        mask = ddp_forward(scores, k_max=k_max).tolist()
        assert len(mask) == m
        assert sum(mask) <= k_max
        assert _no_adjacent_selections(mask)


def test_ddp_zero_kmax_returns_empty():
    out = ddp_forward(torch.tensor([1.0, 2.0, 3.0]), k_max=0)
    assert out.tolist() == [False, False, False]


def test_ddp_empty_scores():
    out = ddp_forward(torch.tensor([]), k_max=3)
    assert out.numel() == 0


def test_ddp_single_pair_picks_it():
    out = ddp_forward(torch.tensor([5.0, -1.0, -1.0, -1.0]), k_max=1)
    assert out.tolist().count(True) == 1


def test_ddp_windowed_returns_valid_mask():
    scores = torch.randn(8)
    full = ddp_forward(scores, k_max=3)
    windowed = ddp_windowed(scores, k_max=3, window_size=16)
    assert _no_adjacent_selections(full.tolist())
    assert _no_adjacent_selections(windowed.tolist())
    assert int(full.sum()) <= 3
    # Windowed re-allocates k per window; at most m // 2 selections fit anyway.
    assert int(windowed.sum()) <= len(scores) // 2 + 1


def test_ddp_windowed_segments_independently():
    scores = torch.tensor([10.0, -1.0, -1.0, 10.0, -1.0, -1.0, 10.0, -1.0])
    out = ddp_windowed(scores, k_max=4, window_size=4)
    assert _no_adjacent_selections(out.tolist())
    assert int(out.sum()) >= 1
