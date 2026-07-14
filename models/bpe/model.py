from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.base import Model as BaseModel
from models.bpe.backbone import Backbone
from models.bpe.tokenizer import Tokenizer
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
        self.embed = nn.Embedding(
            len(self.tokenizer), n_embd, padding_idx=self.tokenizer.pad_token_id
        )
        self.backbone = Backbone(self.cfg)
        self.lm_head = nn.Linear(n_embd, len(self.tokenizer), bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        self.embed.weight = self.lm_head.weight

    def resize_token_embeddings(self, new_vocab: int) -> None:
        # BPE tokenizer grows vocab during `fit()`, so embed + lm_head built at
        # Model.__init__ (vocab=9, specials+bases) must be resized once the
        # fitted vocab is known. Tied weights are preserved.
        if new_vocab <= self.embed.num_embeddings:
            return
        n_embd = self.embed.embedding_dim
        pad_id = self.tokenizer.pad_token_id
        device = self.embed.weight.device
        new_embed = nn.Embedding(new_vocab, n_embd, padding_idx=pad_id).to(device)
        new_lm = nn.Linear(n_embd, new_vocab, bias=False).to(device)
        nn.init.normal_(new_lm.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            new_lm.weight[: self.embed.num_embeddings].copy_(self.embed.weight)
        new_embed.weight = new_lm.weight
        self.embed = new_embed
        self.lm_head = new_lm

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
        attention_mask = input_ids != self.tokenizer.pad_token_id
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
