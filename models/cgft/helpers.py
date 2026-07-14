from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    # Gu 2023 -- Mamba selective state-space (gu2023mamba)
    from mamba_ssm import Mamba2

    _HAS_MAMBA = True
except ImportError:
    Mamba2 = None
    _HAS_MAMBA = False


class RMSNorm(nn.Module):
    # Zhang 2019 -- RMSNorm (zhang2019rmsnorm)
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).sqrt()
        return x / (norm + self.eps) * self.scale


class GatedFFN(nn.Module):
    # Shazeer 2020 -- GLU variants (shazeer2020glu)
    def __init__(self, d_model: int, expansion: int = 4) -> None:
        super().__init__()
        hidden = d_model * expansion
        self.w1 = nn.Linear(d_model, hidden)
        self.w2 = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.out(F.silu(self.w1(x)) * self.w2(x)))


class MambaBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        if not _HAS_MAMBA:
            raise ImportError("mamba_ssm is required for cgft backbone")
        self.mamba = Mamba2(d_model=d_model, d_state=128, chunk_size=32)

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.mamba(x))


class DNAEmbedding(nn.Module):
    def __init__(self, d_model: int, vocab_size: int, padding_idx: int | None = None) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.embed(x))


class MLMHead(nn.Module):
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.linear(self.norm(x)))
