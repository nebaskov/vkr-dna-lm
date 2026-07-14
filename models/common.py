from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from models.base import Model


@dataclass
class BackboneConfig:
    block_size: int = 1024
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1
    bias: bool = False
    causal: bool = False


# Vaswani 2017 -- multi-head self-attention transformer block (vaswani2017attention).
class SelfAttention(nn.Module):
    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError(f"n_embd={cfg.n_embd} not divisible by n_head={cfg.n_head}")
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.causal = cfg.causal

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        b, t, c = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        k = k.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        v = v.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)

        attn_mask: Tensor | None = None
        if attention_mask is not None:
            attn_mask = attention_mask[:, None, None, :].to(dtype=torch.bool).expand(b, 1, t, t)
        if self.causal:
            causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
            attn_mask = causal[None, None] if attn_mask is None else attn_mask & causal[None, None]

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return cast(Tensor, self.resid_dropout(self.c_proj(y)))


class MLP(nn.Module):
    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.dropout(self.c_proj(self.gelu(self.c_fc(x)))))


class Block(nn.Module):
    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = SelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.ln_1(x), attention_mask=attention_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


def init_transformer_weights(module: nn.Module, n_layer: int) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
    for name, p in module.named_parameters():
        if name.endswith("c_proj.weight"):
            torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))


# Su 2024 -- RoFormer rotary position embeddings (su2024roformer).
def precompute_rope_frequencies(dim: int, max_len: int = 2048, base: float = 10000.0) -> Tensor:
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x: Tensor, freqs_cis: Tensor) -> Tensor:
    b, n, d = x.shape
    x_complex = torch.view_as_complex(x.float().reshape(b, n, d // 2, 2))
    x_rot = x_complex * freqs_cis[:n, :].unsqueeze(0)
    return torch.view_as_real(x_rot).reshape(b, n, d).type_as(x)


# --- Per-token log-likelihood extraction (zero-shot likelihood scoring) ---


@torch.no_grad()
def causal_token_logprobs(model: Model, ids: Tensor) -> Tensor:
    """Per-position `log P(x_i | x_<i)` for a causal LM; index 0 is 0 (no prefix)."""
    logits, _, _ = model(ids.unsqueeze(0))
    lp = F.log_softmax(logits[0].float(), dim=-1)  # (T, vocab)
    out = torch.zeros(ids.shape[0], dtype=torch.float32, device=ids.device)
    if ids.shape[0] > 1:
        out[1:] = lp[torch.arange(ids.shape[0] - 1, device=ids.device), ids[1:]]
    return out


@torch.no_grad()
def masked_token_logprobs(model: Model, ids: Tensor, batch_size: int) -> Tensor:
    """Pseudo-log-likelihood: per-position `log P(x_i | x_{≠i})`, masking each token in turn.

    Runs the masked variants in chunks of `batch_size` forward passes.
    """
    t = ids.shape[0]
    mask_id = model.tokenizer.mask_token_id
    out = torch.zeros(t, dtype=torch.float32, device=ids.device)
    for lo in range(0, t, batch_size):
        rows = torch.arange(lo, min(lo + batch_size, t), device=ids.device)
        c = rows.shape[0]
        batch = ids.unsqueeze(0).repeat(c, 1)
        within = torch.arange(c, device=ids.device)
        batch[within, rows] = mask_id
        logits, _, _ = model(batch)  # (C, T, vocab)
        lp = F.log_softmax(logits.float(), dim=-1)
        out[rows] = lp[within, rows, ids[rows]]
    return out
