from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.base import Model as BaseModel
from models.common import masked_token_logprobs

from .backbone import Backbone
from .helpers import DNAEmbedding, MLMHead, RMSNorm
from .tokenizer import Tokenizer


class Model(BaseModel):
    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        d_model: int = 512,
        n_layers_stage_1: int = 4,
        n_heads_stage_1: int = 8,
        n_layers_stage_2: int = 4,
        n_heads_stage_2: int = 8,
        k_max: int = 512,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer()
        vocab_size = len(self.tokenizer)
        self.embed = DNAEmbedding(d_model, vocab_size, padding_idx=self.tokenizer.pad_token_id)
        self.backbone = Backbone(
            d_model=d_model,
            n_layers_stage_1=n_layers_stage_1,
            n_heads_stage_1=n_heads_stage_1,
            n_layers_stage_2=n_layers_stage_2,
            n_heads_stage_2=n_heads_stage_2,
            k_max=k_max,
        )
        self.mlm_head = MLMHead(d_model, vocab_size)
        self.apply(self._init_weights)

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
        h, info = self.backbone.encode(self.embed(input_ids))
        logits = self.mlm_head(h)
        loss: Tensor | None = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss, info

    @torch.no_grad()
    def token_logprobs(self, input_ids: Tensor, *, batch_size: int = 128) -> Tensor:
        return masked_token_logprobs(self, input_ids, batch_size)

    @torch.no_grad()
    def embed_tokens(self, seq: str) -> Tensor:
        ids = self.tokenizer.encode(seq).to(self.device).unsqueeze(0)
        h, _ = self.backbone.encode(self.embed(ids))
        return h.squeeze(0)

    def collator(self, **kwargs: Any) -> Callable[[list[str]], dict[str, Tensor]]:
        from trainers.vanilla.collator import MLMCollator

        return MLMCollator(self.tokenizer, device=self.device, **kwargs)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight, gain=0.3)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.scale)
