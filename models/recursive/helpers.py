"""Adaptive merge primitives: dDP selection, scoring, compaction, span PE."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

NEG_INF = -1e9


class CausalConv1D(nn.Module):
    def __init__(self, d: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size, padding=0, bias=False)
        self.kernel_size = kernel_size

    def forward(self, x: Tensor) -> Tensor:
        x_t = x.transpose(1, 2)
        x_t = F.pad(x_t, (self.kernel_size - 1, 0))
        return cast(Tensor, self.conv(x_t).transpose(1, 2))


@torch.no_grad()
def ddp_forward_batch(scores: Tensor, k_max: int) -> Tensor:
    """Batched hard DP: pick exactly ``min(k_max, m)`` non-overlapping adjacent
    pairs per row, maximising the score sum. ``scores`` (B, M) -> bool (B, M).

    Vectorised. The DP table is ``h[:, i, k]`` = best score sum using exactly
    ``k`` non-adjacent pairs among pairs ``{0 .. i-2}``. Its key identity,

        ``h[i][k] = max over j<=i of (h[j-2][k-1] + s[j-2])``,

    means each count layer ``h[:, :, k]`` is a single cumulative max over the
    sequence axis. The traceback then jumps take-to-take via a precomputed
    "previous take" index, so the whole routine costs O(k) fused scans instead
    of the O(M) Python-loop / O(M) synced traceback of the textbook DP. The
    result is bit-identical to that DP (same ``>=`` tie-breaking).
    """
    b, m = scores.shape
    device = scores.device
    if m == 0 or k_max == 0:
        return torch.zeros(b, m, dtype=torch.bool, device=device)
    k_target = min(k_max, m)

    s = scores.detach().float()
    # forward pass: build h column by column, h[:, :, 0] = 0.
    h = torch.full((b, m + 2, k_target + 1), NEG_INF, device=device)
    h[:, :, 0] = 0.0
    g = torch.full((b, m + 2), NEG_INF, device=device)
    for k in range(1, k_target + 1):
        g[:, 2:] = h[:, :m, k - 1] + s  # g[i] = h[i-2][k-1] + s[i-2]
        h[:, :, k] = torch.cummax(g, dim=1).values

    # taken[:, i, k] = the DP's "take pair i-2" decision at state (i, k)
    taken = torch.zeros((b, m + 2, k_target + 1), dtype=torch.bool, device=device)
    taken[:, 2:, 1:] = (h[:, :m, :k_target] + s.unsqueeze(-1)) >= h[:, 1 : m + 1, 1:]

    # prev_take[:, i, k] = largest i' <= i with taken[:, i', k]  (-1 if none)
    pos = torch.arange(m + 2, device=device).view(1, -1, 1)
    prev_take = torch.cummax(torch.where(taken, pos, torch.full_like(pos, -1)), dim=1).values

    # traceback: up to k_target take-jumps, fully vectorised — no per-step sync
    # and no data-dependent (boolean-mask) indexing. Column m of `sel_buf` is a
    # dump for rows with no further take (k_max may exceed what fits).
    sel_buf = torch.zeros(b, m + 1, dtype=torch.bool, device=device)
    ones = torch.ones(b, 1, dtype=torch.bool, device=device)
    i_state = torch.full((b,), m + 1, dtype=torch.long, device=device)
    alive = torch.ones(b, dtype=torch.bool, device=device)
    for k in range(k_target, 0, -1):
        cand = prev_take[:, :, k].gather(1, i_state.clamp(0, m + 1).unsqueeze(1)).squeeze(1)
        place = alive & (cand >= 2)  # cand == -1 -> no take left
        tgt = torch.where(place, (cand - 2).clamp(0, m - 1), torch.full_like(cand, m))
        sel_buf.scatter_(1, tgt.unsqueeze(1), ones)
        i_state = torch.where(place, cand - 2, i_state).clamp(min=0)
        alive = place
    return sel_buf[:, :m].contiguous()


def ddp_ste_batch(scores: Tensor, k_max: int) -> Tensor:
    """STE selector: hard DP forward, sigmoid(scores) backward.

    Returns a float (B, M) tensor whose forward value matches the hard DP
    selection (0/1) but whose gradient w.r.t. ``scores`` flows through
    ``sigmoid(scores)``. Lets the merge value blend in ``MergeOp`` route LM
    cross-entropy back into ``MergeScore`` without a separate BCE aux loss.
    Reference: Bengio 2013 -- Estimating or propagating gradients through
    stochastic neurons (bengio2013estimating).
    """
    hard = ddp_forward_batch(scores, k_max).float()
    soft = torch.sigmoid(scores)
    return hard + soft - soft.detach()


def ddp_soft_batch(scores: Tensor, k_max: int) -> Tensor:
    """Soft selector: continuous sigmoid(scores) — no hard non-overlap constraint.

    The full log-semiring Viterbi relaxation (Mensch & Blondel 2018 --
    Differentiable Dynamic Programming, menschDifferentiableDynamicProgramming2018)
    would jointly enforce exactly-k non-overlapping pairs while staying
    differentiable; that's future work. This simpler relaxation drops the
    topology constraint and lets every pair have a fractional merge weight,
    which is still a meaningful contrast to the hard DP for the ablation.
    The ``k_max`` argument is accepted for API symmetry but ignored.
    """
    del k_max  # API symmetry; the soft relaxation has no count budget
    return torch.sigmoid(scores)


@torch.no_grad()
def ddp_windowed_batch(scores: Tensor, k_max: int, window_size: int = 512) -> Tensor:
    b, m = scores.shape
    device = scores.device
    selected = torch.zeros(b, m, dtype=torch.bool, device=device)
    if m == 0:
        return selected
    n_full = m + 1
    k_per_window = max(1, int(k_max * window_size / n_full))
    for start in range(0, m, window_size):
        end = min(start + window_size, m)
        w_scores = scores[:, start:end]
        w_k = min(k_per_window, int(w_scores.shape[1]))
        if w_k == 0:
            continue
        selected[:, start:end] = ddp_forward_batch(w_scores, w_k)
    return selected


@torch.no_grad()
def ddp_forward(scores: Tensor, k_max: int) -> Tensor:
    """Single-row wrapper over `ddp_forward_batch`."""
    return ddp_forward_batch(scores.unsqueeze(0), k_max).squeeze(0)


@torch.no_grad()
def ddp_windowed(scores: Tensor, k_max: int, window_size: int = 512) -> Tensor:
    """Single-row wrapper over `ddp_windowed_batch`."""
    return ddp_windowed_batch(scores.unsqueeze(0), k_max, window_size).squeeze(0)


class MergeScore(nn.Module):
    def __init__(self, d_tok: int, d_s: int = 16) -> None:
        super().__init__()
        self.w_p = nn.Linear(d_tok, d_s, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(3 * d_s, d_s),
            nn.GELU(),
            nn.Linear(d_s, 1),
        )

    def forward(self, x: Tensor, tau: float = 1.0) -> Tensor:
        p = self.w_p(x)
        p_left = p[:, :-1, :]
        p_right = p[:, 1:, :]
        feats = torch.cat([p_left, p_right, p_left * p_right], dim=-1)
        return torch.tanh(self.mlp(feats).squeeze(-1)) / tau


def compact_with_keep(x: Tensor, keep_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Drop positions where keep_mask is False, left-align. Returns (compacted, lengths)."""
    b, n = keep_mask.shape
    out_idx = keep_mask.long().cumsum(dim=1) - 1
    lengths = keep_mask.sum(dim=1)
    # CPU fallback: scalar shape derivation, once per call (output tensor needs a static shape).
    n_out = int(lengths.max()) if b > 0 else 0
    if n_out == 0:
        return x.new_zeros((b, 0, *x.shape[2:])), lengths

    safe_idx = torch.where(keep_mask, out_idx, torch.full_like(out_idx, n_out)).clamp(min=0)

    if x.dim() == 2:
        buf = x.new_zeros(b, n_out + 1)
        buf = buf.scatter(1, safe_idx, x)
        return buf[:, :n_out].contiguous(), lengths

    d_extra = x.shape[2:]
    d = 1
    for size in d_extra:
        d *= size
    x_flat = x.reshape(b, n, d)
    buf = x_flat.new_zeros(b, n_out + 1, d)
    idx = safe_idx.unsqueeze(-1).expand(-1, -1, d)
    buf = buf.scatter(1, idx, x_flat)
    out = buf[:, :n_out, :].reshape((b, n_out, *d_extra)).contiguous()
    return out, lengths


class MergeOp(nn.Module):
    def __init__(self, d_tok: int) -> None:
        super().__init__()
        self.w_merge = nn.Linear(2 * d_tok, d_tok, bias=False)

    def forward(
        self,
        x: Tensor,
        selected: Tensor,
        gate: Tensor | None = None,
        blend: str = "ste",
    ) -> Tensor:
        """Merge adjacent pairs flagged by ``selected`` (B, M).

        ``gate`` (B, M), if given, is the differentiable merge probability.
        ``blend`` controls how it combines with the hard ``selected`` mask:

        - ``"ste"`` (default): forward value equals the hard DP selection;
          gradient flows through ``gate``. Bengio 2013 -- straight-through
          estimator (bengio2013estimating).
        - ``"soft"``: forward also reflects the gate magnitude
          (``g = selected.float() * gate``). No STE residual. Used by the
          ``ddp_mode="soft"`` ablation (T1.1).
        """
        _, n, _ = x.shape
        if n == 0 or selected.shape[1] == 0:
            return x
        if gate is None and not bool(selected.any()):
            return x

        pair = torch.cat([x[:, :-1, :], x[:, 1:, :]], dim=-1)
        merged_pair = self.w_merge(pair)
        merged_pair = F.pad(merged_pair, (0, 0, 0, 1))

        sel_full = F.pad(selected, (0, 1), value=False)
        if gate is None:
            chosen = torch.where(sel_full.unsqueeze(-1), merged_pair, x)
        elif blend == "ste":
            gate_full = F.pad(gate, (0, 1), value=0.0)
            g = (sel_full.float() + gate_full - gate_full.detach()).unsqueeze(-1)
            chosen = g * merged_pair + (1.0 - g) * x
        elif blend == "soft":
            gate_full = F.pad(gate, (0, 1), value=0.0)
            g = (sel_full.float() * gate_full).unsqueeze(-1)
            chosen = g * merged_pair + (1.0 - g) * x
        else:
            raise ValueError(f"unknown MergeOp blend {blend!r}; expected 'ste' or 'soft'")

        keep_mask = F.pad(~selected, (1, 0), value=True)
        out, _ = compact_with_keep(chosen, keep_mask)
        return out


class MergeOpMLP(nn.Module):
    """Two-layer MLP-with-Hadamard merge operator (v1 spec).

    Input `[x_i; x_{i+1}; x_i ⊙ x_{i+1}]`, two GELU layers, output `d_tok`.
    Same call signature as `MergeOp` so the two are interchangeable behind
    `Tokenizer.merge_kind`. Used by the T1.3 ablation to test whether the
    legacy MLP+Hadamard merge buys any quality over the simpler linear
    operator. No external paper — older internal spec.
    """

    def __init__(self, d_tok: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3 * d_tok, d_tok),
            nn.GELU(),
            nn.Linear(d_tok, d_tok),
        )

    def forward(
        self,
        x: Tensor,
        selected: Tensor,
        gate: Tensor | None = None,
        blend: str = "ste",
    ) -> Tensor:
        _, n, _ = x.shape
        if n == 0 or selected.shape[1] == 0:
            return x
        if gate is None and not bool(selected.any()):
            return x

        left = x[:, :-1, :]
        right = x[:, 1:, :]
        pair_feats = torch.cat([left, right, left * right], dim=-1)
        merged_pair = self.mlp(pair_feats)
        merged_pair = F.pad(merged_pair, (0, 0, 0, 1))

        sel_full = F.pad(selected, (0, 1), value=False)
        if gate is None:
            chosen = torch.where(sel_full.unsqueeze(-1), merged_pair, x)
        elif blend == "ste":
            gate_full = F.pad(gate, (0, 1), value=0.0)
            g = (sel_full.float() + gate_full - gate_full.detach()).unsqueeze(-1)
            chosen = g * merged_pair + (1.0 - g) * x
        elif blend == "soft":
            gate_full = F.pad(gate, (0, 1), value=0.0)
            g = (sel_full.float() * gate_full).unsqueeze(-1)
            chosen = g * merged_pair + (1.0 - g) * x
        else:
            raise ValueError(f"unknown MergeOpMLP blend {blend!r}; expected 'ste' or 'soft'")

        keep_mask = F.pad(~selected, (1, 0), value=True)
        out, _ = compact_with_keep(chosen, keep_mask)
        return out


class SpanPositionalEncoding(nn.Module):
    def __init__(self, d_tok: int, max_len: int = 256) -> None:
        super().__init__()
        self.length_emb = nn.Embedding(max_len + 1, d_tok)
        self.max_emb = max_len

    def forward(self, x: Tensor, starts: Tensor, ends: Tensor) -> Tensor:
        lens = (ends - starts + 1).clamp(min=0, max=self.max_emb).long()
        return cast(Tensor, x + self.length_emb(lens))
