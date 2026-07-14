from __future__ import annotations

from typing import Literal, cast

import torch
from torch import Tensor, nn

from models.base import ParamLogMixin

DecoderKind = Literal["per_bp", "cross_attn"]


def bp_span_index(starts: Tensor, lengths: Tensor, seq_len: int) -> Tensor:
    """For each raw bp position, the index of the compressed token covering it."""
    b = starts.shape[0]
    device = starts.device
    arange_n = torch.arange(starts.shape[1], device=device).unsqueeze(0)
    valid_span = arange_n < lengths.unsqueeze(1)
    starts_safe = starts.clamp(min=0, max=seq_len - 1)
    marker = torch.zeros(b, seq_len, dtype=torch.long, device=device)
    marker.scatter_add_(1, starts_safe, valid_span.long())
    return (marker.cumsum(dim=1) - 1).clamp(min=0)


class _PerBpDecoder(nn.Module):
    """Per-bp logits with a position-resolved, contextual readout.

    Each base pair reads a blend of its span's backbone state and the two
    neighbouring spans, weighted by the bp's offset within its span — so two
    masked bp inside the same merged token get genuinely different context, not
    just an implicit RoPE phase.
    """

    def __init__(
        self,
        d_backbone: int,
        d_tok: int,
        vocab_size: int,
        dropout: float = 0.1,
        max_span: int = 64,
    ) -> None:
        super().__init__()
        self.d_backbone = d_backbone
        self.d_tok = d_tok
        self.vocab_size = vocab_size
        self.max_span = max_span
        self.emb_q = nn.Embedding(vocab_size, d_backbone)
        self.offset_emb = nn.Embedding(max_span, d_backbone)
        self.w_ctx = nn.Linear(d_backbone, d_backbone, bias=False)
        self.w_skip = nn.Linear(d_tok, d_backbone, bias=False)
        # intra-span offset -> convex weights over {prev, self, next} span states
        self.blend = nn.Linear(d_backbone, 3)
        self.bos_state = nn.Parameter(torch.zeros(d_backbone))
        self.ln = nn.LayerNorm(d_backbone)
        self.dropout = nn.Dropout(dropout)
        self.lm_head = nn.Linear(d_backbone, vocab_size, bias=False)

    def forward(
        self,
        input_ids: Tensor,
        backbone_out: Tensor,
        starts: Tensor,
        lengths: Tensor,
        raw_embs: Tensor,
        bos_token_id: int,
        causal: bool,
    ) -> Tensor:
        b, length = input_ids.shape
        d = self.d_backbone
        device = input_ids.device
        t_tok = backbone_out.shape[1]

        span_idx = bp_span_index(starts, lengths, length)
        span_start = torch.gather(starts.clamp(min=0, max=length - 1), 1, span_idx)
        offset = (torch.arange(length, device=device).unsqueeze(0) - span_start).clamp(
            min=0, max=self.max_span - 1
        )
        offset_e = self.offset_emb(offset)
        has_past = (span_idx >= 1).unsqueeze(-1)
        bos = self.bos_state.view(1, 1, d).to(backbone_out.dtype).expand(b, length, d)

        if causal:
            prev_idx = (span_idx - 1).clamp(min=0).unsqueeze(-1).expand(b, length, d)
            ctx = torch.where(has_past, torch.gather(backbone_out, 1, prev_idx), bos)
            q_ids = torch.cat(
                [
                    torch.full((b, 1), bos_token_id, dtype=torch.long, device=device),
                    input_ids[:, :-1],
                ],
                dim=1,
            )
            q_emb = self.emb_q(q_ids)
        else:
            self_idx = span_idx.unsqueeze(-1).expand(b, length, d)
            prev_idx = (span_idx - 1).clamp(min=0).unsqueeze(-1).expand(b, length, d)
            next_idx = (span_idx + 1).clamp(max=t_tok - 1).unsqueeze(-1).expand(b, length, d)
            z_self = torch.gather(backbone_out, 1, self_idx)
            z_prev = torch.where(has_past, torch.gather(backbone_out, 1, prev_idx), bos)
            z_next = torch.gather(backbone_out, 1, next_idx)
            w = torch.softmax(self.blend(offset_e), dim=-1)
            ctx = w[..., 0:1] * z_prev + w[..., 1:2] * z_self + w[..., 2:3] * z_next
            q_emb = self.emb_q(input_ids)

        ctx = self.w_ctx(ctx)
        skip = self.w_skip(raw_embs)
        h = self.dropout(self.ln(ctx + q_emb + skip + offset_e))
        return cast(Tensor, self.lm_head(h))


class _CrossAttnDecoder(nn.Module):
    """Full cross-attention decoder: bp queries attend over all spans.

    Plan T1.4 alternative — `O(L · T_comp · d_backbone)` work per call vs the
    per-bp gather. Causal queries are not supported (raises); the default
    MLM training path is non-causal, which is what this variant exists for.
    """

    def __init__(
        self,
        d_backbone: int,
        d_tok: int,
        vocab_size: int,
        dropout: float = 0.1,
        max_span: int = 64,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.d_backbone = d_backbone
        self.d_tok = d_tok
        self.vocab_size = vocab_size
        self.max_span = max_span
        self.emb_q = nn.Embedding(vocab_size, d_backbone)
        self.offset_emb = nn.Embedding(max_span, d_backbone)
        self.w_skip = nn.Linear(d_tok, d_backbone, bias=False)
        self.attn = nn.MultiheadAttention(d_backbone, n_heads, dropout=dropout, batch_first=True)
        self.ln_q = nn.LayerNorm(d_backbone)
        self.ln_out = nn.LayerNorm(d_backbone)
        self.dropout = nn.Dropout(dropout)
        self.lm_head = nn.Linear(d_backbone, vocab_size, bias=False)

    def forward(
        self,
        input_ids: Tensor,
        backbone_out: Tensor,
        starts: Tensor,
        lengths: Tensor,
        raw_embs: Tensor,
        bos_token_id: int,
        causal: bool,
    ) -> Tensor:
        if causal:
            raise NotImplementedError(
                "_CrossAttnDecoder does not implement causal decoding; the recursive "
                "model's MLM default is non-causal. Use kind='per_bp' for causal."
            )
        del bos_token_id  # unused: queries come from input_ids directly
        _b, length = input_ids.shape
        t_comp = backbone_out.shape[1]

        span_idx = bp_span_index(starts, lengths, length)
        span_start = torch.gather(starts.clamp(min=0, max=length - 1), 1, span_idx)
        offset = (torch.arange(length, device=input_ids.device).unsqueeze(0) - span_start).clamp(
            min=0, max=self.max_span - 1
        )
        q = self.ln_q(self.emb_q(input_ids) + self.offset_emb(offset) + self.w_skip(raw_embs))

        # key_padding_mask: True for padded compressed-token positions.
        kp = torch.arange(t_comp, device=input_ids.device).unsqueeze(0) >= lengths.unsqueeze(1)
        attn_out, _ = self.attn(
            q, backbone_out, backbone_out, key_padding_mask=kp, need_weights=False
        )
        h = self.dropout(self.ln_out(q + attn_out))
        return cast(Tensor, self.lm_head(h))


class Decoder(nn.Module, ParamLogMixin):
    """Per-bp logits dispatcher.

    Plan T1.4: `kind="per_bp"` (default) uses the gather-based decoder; the
    `"cross_attn"` variant runs a single multi-head cross-attention layer
    with bp queries over the span axis.
    """

    def __init__(
        self,
        d_backbone: int,
        d_tok: int,
        vocab_size: int,
        dropout: float = 0.1,
        max_span: int = 64,
        kind: DecoderKind = "per_bp",
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        if kind not in {"per_bp", "cross_attn"}:
            raise ValueError(f"decoder kind must be 'per_bp' or 'cross_attn', got {kind!r}")
        self.kind: DecoderKind = kind
        self.d_backbone = d_backbone
        self.d_tok = d_tok
        self.vocab_size = vocab_size
        self.max_span = max_span
        self._impl: nn.Module = (
            _PerBpDecoder(d_backbone, d_tok, vocab_size, dropout, max_span)
            if kind == "per_bp"
            else _CrossAttnDecoder(d_backbone, d_tok, vocab_size, dropout, max_span, n_heads)
        )

    def forward(
        self,
        input_ids: Tensor,
        backbone_out: Tensor,
        starts: Tensor,
        lengths: Tensor,
        raw_embs: Tensor,
        bos_token_id: int,
        causal: bool,
    ) -> Tensor:
        return cast(
            Tensor,
            self._impl(
                input_ids=input_ids,
                backbone_out=backbone_out,
                starts=starts,
                lengths=lengths,
                raw_embs=raw_embs,
                bos_token_id=bos_token_id,
                causal=causal,
            ),
        )
