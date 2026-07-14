from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.base import Model as BaseModel
from models.char.backbone import Backbone
from models.char.tokenizer import Tokenizer
from models.common import BackboneConfig, causal_token_logprobs, masked_token_logprobs


class Model(BaseModel):
    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        block_size: int = 1024,
        n_layer: int = 6,
        n_head: int = 8,
        n_embd: int = 256,
        dropout: float = 0.1,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer()
        self.cfg = BackboneConfig(
            block_size=block_size,
            n_layer=n_layer,
            n_head=n_head,
            n_embd=n_embd,
            dropout=dropout,
            causal=causal,
        )
        self.d_backbone = n_embd
        self.embed = nn.Embedding(
            len(self.tokenizer), n_embd, padding_idx=self.tokenizer.pad_token_id
        )
        self.backbone = Backbone(self.cfg)
        self.lm_head = nn.Linear(n_embd, len(self.tokenizer), bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        self.embed.weight = self.lm_head.weight

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
        attention_mask = (
            (input_ids != self.tokenizer.pad_token_id) if input_ids is not None else None
        )
        x = self.embed(input_ids)
        h = self.backbone(x, attention_mask=attention_mask)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss, {}

    def pool(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Mean-pool transformer outputs over real (non-pad) positions for fine-tuning."""
        if attention_mask is None:
            attention_mask = (input_ids != self.tokenizer.pad_token_id)
        x = self.embed(input_ids)
        h = self.backbone(x, attention_mask=attention_mask)
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    @torch.no_grad()
    def token_logprobs(self, input_ids: Tensor, *, batch_size: int = 128) -> Tensor:
        if self.cfg.causal:
            return causal_token_logprobs(self, input_ids)
        return masked_token_logprobs(self, input_ids, batch_size)

    @torch.no_grad()
    def embed_tokens(self, seq: str) -> Tensor:
        ids = self.tokenizer.encode(seq).to(self.device).unsqueeze(0)
        mask = ids != self.tokenizer.pad_token_id
        return cast(Tensor, self.backbone(self.embed(ids), attention_mask=mask).squeeze(0))

    def collator(self, **kwargs: Any) -> Callable[[list[str]], dict[str, Tensor]]:
        from trainers.vanilla.collator import MLMCollator

        return MLMCollator(self.tokenizer, device=self.device, **kwargs)
