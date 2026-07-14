from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.base import Model as BaseModel
from models.common import BackboneConfig, init_transformer_weights, masked_token_logprobs
from models.recursive.backbone import Backbone as TransformerBackbone

from .backbone import Backbone
from .helpers import DilatedConvStack
from .tokenizer import Tokenizer


class AlphaScatterMLMHead(nn.Module):
    """Scatter contextualised token reps back to per-nucleotide logits using CIF alphas."""

    def __init__(
        self,
        dim: int,
        vocab_size: int,
        conv_layers: int = 2,
        conv_kernel: int = 5,
    ) -> None:
        super().__init__()
        dilations = tuple(2**i for i in range(conv_layers))
        self.refine = DilatedConvStack(dim, conv_kernel, dilations)
        self.head = nn.Linear(dim, vocab_size)

    def forward(
        self,
        z_tokens: Tensor,
        alphas: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        scattered = torch.einsum("blk,bkd->bld", alphas, z_tokens)
        h = self.refine(scattered, attention_mask=attention_mask)
        out: Tensor = self.head(h)
        return out


class Model(BaseModel):
    """CIF encoder + GPT backbone DNA LM. Char-level inputs, dynamic compression via CIF."""

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        d_model: int = 512,
        conv_kernel: int = 5,
        conv_dilations: tuple[int, ...] = (1, 2, 4, 8),
        cif_target_factor: float = 4.0,
        cif_eps: float = 1e-3,
        d_backbone: int = 512,
        n_layer: int = 16,
        n_head: int = 16,
        block_size: int = 1024,
        dropout: float = 0.1,
        decoder_conv_layers: int = 4,
        decoder_conv_kernel: int = 5,
        lambda_comp: float = 1e-2,
        lambda_qty: float = 0.0,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer()
        vocab_size = len(self.tokenizer)
        self.d_backbone = d_backbone
        self.lambda_comp = lambda_comp
        self.lambda_qty = lambda_qty
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=self.tokenizer.pad_token_id)
        self.backbone = Backbone(
            d_model=d_model,
            conv_kernel=conv_kernel,
            conv_dilations=conv_dilations,
            cif_target_factor=cif_target_factor,
            cif_eps=cif_eps,
        )
        cfg = BackboneConfig(
            block_size=block_size,
            n_layer=n_layer,
            n_head=n_head,
            n_embd=d_backbone,
            dropout=dropout,
            causal=False,
        )
        self.transformer = TransformerBackbone(cfg)
        self.decoder = AlphaScatterMLMHead(
            dim=d_model,
            vocab_size=vocab_size,
            conv_layers=decoder_conv_layers,
            conv_kernel=decoder_conv_kernel,
        )
        init_transformer_weights(self.transformer, n_layer=n_layer)

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        conservation: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        x = self.embed(input_ids)
        z_tokens, _h_local, cif_out = self.backbone.encode(x, attention_mask=attention_mask)
        token_mask = cif_out.token_padding_mask
        z = self.transformer(z_tokens, attention_mask=token_mask)
        logits = self.decoder(z, cif_out.alphas, attention_mask=attention_mask)

        loss: Tensor | None = None
        info: dict[str, Any] = {
            "p": cif_out.p,
            "alphas": cif_out.alphas,
            "cif_lengths": cif_out.cif_lengths,
            "token_padding_mask": cif_out.token_padding_mask,
        }
        if labels is not None:
            ce = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
            target_rate = 1.0 / self.backbone.cif.target_factor
            p_mask = attention_mask.to(cif_out.p.dtype)
            # Quantity loss: |per-sequence mean(p) - target_rate| averaged over batch.
            # Prevents CIF from collapsing to p~0 when lambda_comp pushes p downward.
            mean_p_per_seq = (cif_out.p * p_mask).sum(dim=1) / p_mask.sum(dim=1).clamp(min=1)
            qty = (mean_p_per_seq - target_rate).abs().mean()
            if conservation is not None:
                # Siepel 2005 -- phastCons conservation-weighted compression (siepel2005phastcons)
                # Two-sided: penalise not-firing at conserved sites AND firing at non-conserved sites.
                s = conservation.to(cif_out.p.dtype)
                comp = (s * (1.0 - cif_out.p) + (1.0 - s) * cif_out.p)
                comp = (comp * p_mask).sum() / p_mask.sum().clamp(min=1)
            else:
                comp = (mean_p_per_seq.mean() - target_rate).pow(2)
            aux = self.lambda_qty * qty + self.lambda_comp * comp
            loss = ce + aux
            info["aux_loss"] = aux
            info["qty_loss"] = qty
            info["comp_loss"] = comp
        return logits, loss, info

    def pool(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Mean-pool per-nucleotide features `(B, d_backbone)` for fine-tuning.

        Scatters compressed token representations back to nucleotide resolution
        via CIF alphas (matching embed_tokens), then mean-pools over real positions.
        """
        if attention_mask is None:
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        x = self.embed(input_ids)
        z_tokens, _h_local, cif_out = self.backbone.encode(x, attention_mask=attention_mask)
        z = self.transformer(z_tokens, attention_mask=cif_out.token_padding_mask)
        scattered = torch.einsum("blk,bkd->bld", cif_out.alphas, z)  # (B, L, d_backbone)
        m = attention_mask.unsqueeze(-1).to(scattered.dtype)
        return (scattered * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    @torch.no_grad()
    def token_logprobs(self, input_ids: Tensor, *, batch_size: int = 128) -> Tensor:
        return masked_token_logprobs(self, input_ids, batch_size)

    @torch.no_grad()
    def embed_tokens(self, seq: str) -> Tensor:
        ids = self.tokenizer.encode(seq).to(self.device).unsqueeze(0)
        attention_mask = torch.ones_like(ids)
        x = self.embed(ids)
        z_tokens, _h_local, cif_out = self.backbone.encode(x, attention_mask=attention_mask)
        z = self.transformer(z_tokens, attention_mask=cif_out.token_padding_mask)
        scattered = torch.einsum("blk,bkd->bld", cif_out.alphas, z)
        return scattered.squeeze(0)

    def collator(self, **kwargs: Any) -> Callable[[list[str]], dict[str, Tensor]]:
        from trainers.vanilla.collator import MLMCollator

        return MLMCollator(self.tokenizer, device=self.device, **kwargs)
