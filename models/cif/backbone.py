from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from models.base import Backbone as BaseBackbone

from .helpers import DilatedConvStack


@dataclass
class CIFOutput:
    z_tokens: Tensor
    p: Tensor
    alphas: Tensor
    cif_lengths: Tensor
    token_padding_mask: Tensor


# Dong 2020 -- Continuous Integrate-and-Fire (dong2020cif)
class CIF(nn.Module):
    """Continuous Integrate-and-Fire dynamic tokenization.

    Per-position boundary probability p_t = sigmoid(W h_t + b) is accumulated via
    cumsum; a token boundary fires at every integer crossing. The crossing
    nucleotide's weight is differentiably split between two adjacent tokens, so
    sum_t alpha_{t,k} = 1 for every fired token k.
    """

    def __init__(self, dim: int, target_factor: float = 4.0, eps: float = 1e-3) -> None:
        super().__init__()
        if target_factor <= 1.0:
            raise ValueError(f"target_factor must be > 1, got {target_factor}")
        self.target_factor = target_factor
        self.eps = eps
        self.proj = nn.Linear(dim, 1)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.fill_(-math.log(target_factor - 1.0))

    def forward(self, h: Tensor, attention_mask: Tensor | None = None) -> CIFOutput:
        bsz, length, _ = h.shape
        device = h.device
        if attention_mask is None:
            mask = torch.ones(bsz, length, dtype=h.dtype, device=device)
        else:
            mask = attention_mask.to(h.dtype)

        p = torch.sigmoid(self.proj(h).squeeze(-1)) * mask
        cumsum = p.cumsum(dim=1)
        pre_cumsum = cumsum - p
        k0 = pre_cumsum.floor().long()
        k1 = cumsum.floor().long()
        crossed = k1 > k0
        boundary = (k0 + 1).to(p.dtype)
        weight_k0 = torch.where(crossed, boundary - pre_cumsum, p)
        weight_k1 = torch.where(crossed, cumsum - boundary, torch.zeros_like(p))

        last_cumsum = cumsum.gather(
            1, mask.long().sum(dim=1, keepdim=True).clamp(min=1) - 1
        ).squeeze(1)
        # CPU fallback: scalar n_max needed to allocate the alpha buffer.
        cif_lengths = last_cumsum.floor().long()
        n_max = int(cif_lengths.max().clamp(min=1).item())
        buf = torch.zeros(bsz, length, n_max + 1, dtype=h.dtype, device=device)
        k0_safe = k0.clamp(max=n_max)
        k1_safe = k1.clamp(max=n_max)
        buf.scatter_add_(2, k0_safe.unsqueeze(-1), weight_k0.unsqueeze(-1))
        buf.scatter_add_(
            2,
            k1_safe.unsqueeze(-1),
            (weight_k1 * crossed.to(p.dtype)).unsqueeze(-1),
        )
        alphas = buf[:, :, :n_max].contiguous()
        z_tokens = torch.einsum("blk,bld->bkd", alphas, h)
        token_idx = torch.arange(n_max, device=device).unsqueeze(0).expand(bsz, -1)
        token_padding_mask = token_idx < cif_lengths.unsqueeze(1)
        return CIFOutput(
            z_tokens=z_tokens,
            p=p,
            alphas=alphas,
            cif_lengths=cif_lengths,
            token_padding_mask=token_padding_mask,
        )


class Backbone(BaseBackbone):
    """Dilated conv encoder + CIF tokenizer. Produces compressed token sequence."""

    def __init__(
        self,
        d_model: int = 512,
        conv_kernel: int = 5,
        conv_dilations: tuple[int, ...] = (1, 2, 4, 8),
        cif_target_factor: float = 4.0,
        cif_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.conv = DilatedConvStack(d_model, conv_kernel, conv_dilations)
        self.cif = CIF(d_model, cif_target_factor, cif_eps)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        z_tokens, _, _ = self.encode(x, attention_mask)
        return z_tokens

    def encode(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, CIFOutput]:
        attn_long = (
            attention_mask.long()
            if attention_mask is not None
            else torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        )
        h_local = self.conv(x, attention_mask=attn_long)
        cif_out = self.cif(h_local, attention_mask=attn_long)
        return cif_out.z_tokens, h_local, cif_out
