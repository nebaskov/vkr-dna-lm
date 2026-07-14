import torch
from models.recursive.helpers import (
    CausalConv1D,
    MergeOp,
    MergeScore,
    compact_with_keep,
    ddp_forward,
    ddp_forward_batch,
    ddp_windowed,
    ddp_windowed_batch,
)


def _no_adjacent(mask: torch.Tensor) -> bool:
    return bool(((mask[..., :-1] & mask[..., 1:]).sum() == 0).item())


def test_ddp_forward_picks_topk():
    scores = torch.tensor([0.1, 0.9, 0.2, 0.8, 0.05, 0.7])
    mask = ddp_forward(scores, k_max=2)
    assert mask.shape == (6,)
    assert mask.dtype == torch.bool
    assert int(mask.sum().item()) <= 2
    assert _no_adjacent(mask)


def test_ddp_windowed_matches_full_for_single_window():
    torch.manual_seed(0)
    scores = torch.randn(2, 30)
    # Pick window_size and k_max so the per-window budget equals k_max:
    # K_per_window = int(k_max * window_size / (M+1)) with window_size = M+1, k_max=5 → 5.
    full = ddp_forward_batch(scores, k_max=5)
    windowed = ddp_windowed_batch(scores, k_max=5, window_size=31)
    assert torch.equal(full, windowed)


def test_ddp_windowed_returns_valid_mask():
    torch.manual_seed(1)
    scores = torch.randn(20)
    mask = ddp_windowed(scores, k_max=4, window_size=8)
    assert mask.shape == (20,)
    assert _no_adjacent(mask)


def test_compact_with_keep_shapes():
    x = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    keep = torch.tensor(
        [[True, False, True, True, False, True], [True, True, False, False, True, False]]
    )
    out, lengths = compact_with_keep(x, keep)
    assert out.shape == (2, 4)
    assert lengths.tolist() == [4, 3]
    # Padding tail is zero where length < n_out:
    assert out[1, 3].item() == 0.0
    # 3D path
    x3 = torch.arange(24, dtype=torch.float32).reshape(2, 6, 2)
    out3, lengths3 = compact_with_keep(x3, keep)
    assert out3.shape == (2, 4, 2)
    assert lengths3.tolist() == [4, 3]


def test_merge_score_shape():
    score = MergeScore(d_tok=8, d_s=4)
    x = torch.randn(3, 5, 8)
    s = score(x)
    assert s.shape == (3, 4)


def test_merge_op_halves_length():
    merge = MergeOp(d_tok=8)
    x = torch.randn(2, 6, 8)
    selected = torch.tensor(
        [
            [True, False, True, False, True],
            [True, False, True, False, True],
        ]
    )
    out = merge(x, selected)
    assert out.shape == (2, 3, 8)


def test_merge_op_ste_forward_matches_hard():
    """The straight-through gate must not change the forward value."""
    torch.manual_seed(0)
    merge = MergeOp(d_tok=8)
    x = torch.randn(2, 6, 8)
    selected = torch.tensor([[True, False, True, False, True], [True, False, True, False, True]])
    gate = torch.rand(2, 5)
    hard = merge(x, selected)
    ste = merge(x, selected, gate=gate)
    assert torch.allclose(hard, ste, atol=1e-6)


def test_merge_op_ste_passes_gradient_to_gate():
    torch.manual_seed(0)
    merge = MergeOp(d_tok=8)
    x = torch.randn(2, 6, 8)
    selected = torch.tensor([[True, False, True, False, True], [True, False, False, True, False]])
    gate = torch.rand(2, 5, requires_grad=True)
    out = merge(x, selected, gate=gate)
    out.sum().backward()
    assert gate.grad is not None
    assert bool((gate.grad.abs() > 0).any())


def test_causal_conv1d_shape_and_causality():
    conv = CausalConv1D(d=4, kernel_size=3)
    x = torch.randn(1, 8, 4)
    y1 = conv(x)
    assert y1.shape == x.shape
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, 4)
    y2 = conv(x2)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-6)
