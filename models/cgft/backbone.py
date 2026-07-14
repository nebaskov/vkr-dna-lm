from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.base import Backbone as BaseBackbone

from .helpers import GatedFFN, MambaBlock, RMSNorm


class HybridBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.norm3 = RMSNorm(d_model)
        self.mamba = MambaBlock(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, batch_first=True, dropout=0.1
        )
        self.ffn = GatedFFN(d_model)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mamba(self.norm1(x))
        x_norm = self.norm2(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        attn_out = torch.nan_to_num(attn_out)
        x = x + attn_out
        x = x + self.ffn(self.norm3(x))
        return x


class HybridEncoder(nn.Module):
    def __init__(self, d_model: int, n_layers: int, n_heads: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([HybridBlock(d_model, n_heads) for _ in range(n_layers)])

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Segmenter(nn.Module):
    """Differentiable variable-length segmenter producing K_max soft tokens."""

    def __init__(
        self,
        d_model: int,
        k_max: int = 512,
        tau_min: float = 0.05,
        alpha: float = 0.2,
    ) -> None:
        super().__init__()
        self.log_delta = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("lambda_max", torch.tensor(10.0))
        self.d_model = d_model
        self.k_max = k_max
        self.tau_min = tau_min
        self.alpha = alpha
        self.confidence_mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        self.lambda_mlp = nn.Sequential(
            nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        _, length, _ = h.shape
        device = h.device

        conf_raw = self.confidence_mlp(h).squeeze(-1)
        conf = torch.sigmoid(torch.clamp(conf_raw, -10, 10))

        h_left = torch.roll(h, 1, 1)
        h_right = torch.roll(h, -1, 1)
        diff = h_right - h_left
        features = torch.cat([h, diff, h * diff], dim=-1)
        lda_raw = torch.clamp(self.lambda_mlp(features).squeeze(-1), -5, 5)
        lda = F.softplus(lda_raw) * (0.5 + 0.5 * conf)
        lda = lda / (lda.sum(dim=-1, keepdim=True).detach() + 1e-8) * length

        lam = torch.cumsum(lda, dim=1)
        delta = torch.exp(torch.clamp(self.log_delta, -5, 2))

        s = torch.clamp(lam / (lam[:, -1:].detach() + 1e-6) * self.k_max, 0, self.k_max)
        tau = torch.clamp(self.tau_min + self.alpha * (1 - conf), min=1e-3)
        k = torch.arange(self.k_max, device=device).view(1, self.k_max, 1)
        s_exp = s.unsqueeze(1)

        left = torch.sigmoid(torch.clamp((s_exp - k) / tau.unsqueeze(1), -50, 50))
        right = torch.sigmoid(torch.clamp(((k + 1) - s_exp) / tau.unsqueeze(1), -50, 50))
        g = left * right
        g = g / g.sum(dim=1, keepdim=True).clamp_min(1e-4)
        g = torch.clamp(g, min=1e-8)
        tokens = torch.einsum("bkl,bld->bkd", g, h)
        boundary_in = torch.clamp(
            (torch.sin(math.pi * lam / (delta + 1e-8)) ** 2) / (tau + 1e-6), -50, 0
        )
        boundary = torch.exp(-boundary_in)
        return tokens, lda, conf, g, boundary, lam


class Backbone(BaseBackbone):
    """Two-stage hybrid Mamba/attention encoder with a learned segmenter in the middle."""

    def __init__(
        self,
        d_model: int = 512,
        n_layers_stage_1: int = 4,
        n_heads_stage_1: int = 8,
        n_layers_stage_2: int = 4,
        n_heads_stage_2: int = 8,
        k_max: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.encoder1 = HybridEncoder(d_model, n_layers_stage_1, n_heads_stage_1)
        self.pre_token_norm = RMSNorm(d_model)
        self.segmenter = Segmenter(d_model, k_max=k_max)
        self.encoder2 = HybridEncoder(d_model, n_layers_stage_2, n_heads_stage_2)
        self.gate = nn.Linear(d_model, 1)

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        h, _ = self.encode(x)
        return h

    def encode(self, h: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        h = self.encoder1(h)
        h = self.pre_token_norm(h)
        tokens, lda, conf, g, boundary, lam = self.segmenter(h)
        tokens = self.encoder2(tokens)
        h_recon = torch.einsum("blk,bkd->bld", g.transpose(1, 2), tokens)
        gate = torch.sigmoid(self.gate(h))
        h = h + gate * h_recon
        info = {"lda": lda, "confidence": conf, "g": g, "boundary": boundary, "lambda": lam}
        return h, info
