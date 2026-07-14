from __future__ import annotations

from typing import cast

from torch import Tensor, nn

from models.base import Backbone as BaseBackbone
from models.common import BackboneConfig, Block


class Backbone(BaseBackbone):
    def __init__(self, cfg: BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        # Weights are initialised once by the owning Model via
        # `init_transformer_weights`; a second pass here would be redundant.

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        _, t, _ = x.shape
        pos = self.wpe.weight[:t]
        x = self.drop(x + pos)
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        return cast(Tensor, self.ln_f(x))
