from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.base import Model as BaseModel
from models.common import BackboneConfig, init_transformer_weights, masked_token_logprobs
from models.recursive.backbone import Backbone
from models.recursive.decoder import Decoder, DecoderKind
from models.recursive.tokenizer import Tokenizer


class Model(BaseModel):
    """Adaptive recursive model: tokenizer merges → backbone → per-bp decoder. MLM by default."""

    tokenizer: Tokenizer

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        d_tok: int = 64,
        d_backbone: int = 256,
        n_layer: int = 6,
        n_head: int = 8,
        max_len: int = 512,
        dropout: float = 0.1,
        causal: bool = False,
        aux_score_supervision: bool = True,
        decoder_kind: DecoderKind = "per_bp",
    ) -> None:
        super().__init__()
        self.tokenizer = (
            tokenizer if tokenizer is not None else Tokenizer(d_tok=d_tok, max_len=max_len)
        )
        if self.tokenizer.target_tokens > max_len:
            raise ValueError(
                f"tokenizer.target_tokens ({self.tokenizer.target_tokens}) must be <= "
                f"model.max_len ({max_len}); the backbone's positional embedding cannot index "
                f"sequences longer than max_len."
            )
        self.d_tok = self.tokenizer.d_tok
        self.d_backbone = d_backbone
        self.causal = causal
        self.aux_score_supervision = aux_score_supervision

        self.tokenizer.w_up = nn.Linear(self.d_tok, d_backbone, bias=False)
        self.cfg = BackboneConfig(
            block_size=max_len,
            n_layer=n_layer,
            n_head=n_head,
            n_embd=d_backbone,
            dropout=dropout,
            causal=causal,
        )
        self.backbone = Backbone(self.cfg)
        # Plan T1.4: decoder_kind=='cross_attn' swaps the gather-based per-bp
        # readout for a single MHA cross-attention layer.
        self.decoder = Decoder(
            d_backbone=d_backbone,
            d_tok=self.d_tok,
            vocab_size=len(self.tokenizer),
            dropout=dropout,
            kind=decoder_kind,
        )
        init_transformer_weights(self, n_layer=n_layer)

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
        tok_out = self.tokenizer(input_ids)
        z = tok_out["token_embeddings"]
        starts = tok_out["starts"]
        lengths = tok_out["lengths"]
        raw_embs = tok_out["raw_embeddings"]

        z = self.backbone(z)
        logits = self.decoder(
            input_ids=input_ids,
            backbone_out=z,
            starts=starts,
            lengths=lengths,
            raw_embs=raw_embs,
            bos_token_id=self.tokenizer.bos_token_id,
            causal=self.causal,
        )

        loss: Tensor | None = None
        info: dict[str, Any] = {
            "starts": starts,
            "ends": tok_out["ends"],
            "lengths": lengths,
            "n_tokens": z.size(1),
            "scores": tok_out["scores"],
            "selected": tok_out["selected"],
        }
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
            if self.aux_score_supervision and tok_out["scores"]:
                aux = self._aux_loss(tok_out["scores"], tok_out["selected"])
                info["aux_loss"] = aux
        return logits, loss, info

    @staticmethod
    def _aux_loss(scores: list[Tensor], selected: list[Tensor]) -> Tensor:
        """Optional self-consistency loss: align scores with the DP selection.

        Since the tokenizer's straight-through merge gate already routes the LM
        cross-entropy gradient into `score_fn`, this is a secondary regulariser,
        not the primary training signal — it may be left at weight 0.
        """
        terms: list[Tensor] = []
        for s, sel in zip(scores, selected, strict=True):
            target = sel.float()
            terms.append(F.binary_cross_entropy_with_logits(s, target))
        return torch.stack(terms).mean()

    @torch.no_grad()
    def token_logprobs(self, input_ids: Tensor, *, batch_size: int = 128) -> Tensor:
        # The per-bp decoder reconstructs `logits[i]` even from a compressed context,
        # so the masked-loop pseudo-LL is well-defined whether or not `causal`.
        return masked_token_logprobs(self, input_ids, batch_size)

    @torch.no_grad()
    def embed_tokens(self, seq: str) -> Tensor:
        ids = self.tokenizer.encode(seq).to(self.device).unsqueeze(0)
        z = self.tokenizer(ids)["token_embeddings"]  # (1, n_tok, d_backbone)
        return cast(Tensor, self.backbone(z).squeeze(0))

    # Schiff 2024 -- Caduceus full FT pool (schiff2024caduceus)
    def pool(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Mean-pool backbone features over real (non-padding) compressed tokens.

        `attention_mask` (B, L) marks real base pairs; it is threaded into the
        tokenizer (so padding never merges into real tokens) and into the
        backbone, and the final mean skips padding tokens.
        """
        tok = self.tokenizer(input_ids, attention_mask=attention_mask)
        z = tok["token_embeddings"]  # (B, T_comp, d_tok->d_backbone)
        if attention_mask is None:
            return cast(Tensor, self.backbone(z).mean(dim=1))
        lengths = tok["lengths"]  # (B,) real token count
        t = z.size(1)
        token_mask = torch.arange(t, device=z.device).unsqueeze(0) < lengths.unsqueeze(1)
        z = self.backbone(z, attention_mask=token_mask)
        m = token_mask.unsqueeze(-1).to(z.dtype)
        return cast(Tensor, (z * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0))

    def collator(self, **kwargs: Any) -> Callable[[list[str]], dict[str, Tensor]]:
        from trainers.vanilla.collator import MLMCollator

        return MLMCollator(self.tokenizer, device=self.device, **kwargs)
