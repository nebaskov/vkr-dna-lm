from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn


class DilatedConvBlock(nn.Module):
    def __init__(self, dim: int, kernel: int, dilation: int) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError(f"kernel must be odd for symmetric padding, got {kernel}")
        self.kernel = kernel
        self.dilation = dilation
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel, dilation=dilation)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        pad = (self.kernel - 1) // 2 * self.dilation
        h = x.transpose(1, 2)
        h = F.pad(h, (pad, pad))
        h = self.conv(h)
        h = h.transpose(1, 2)
        out: Tensor = self.norm(F.gelu(h) + x)
        return out


class DilatedConvStack(nn.Module):
    """Bidirectional dilated 1D conv stack producing context-enriched embeddings."""

    def __init__(self, dim: int, kernel: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([DilatedConvBlock(dim, kernel, d) for d in dilations])

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks:
            x = block(x)
            if attention_mask is not None:
                x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        return x
