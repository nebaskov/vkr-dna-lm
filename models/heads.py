"""Model-agnostic classification head for full fine-tuning.

# Schiff 2024 -- Caduceus full FT classification head (schiff2024caduceus)
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.base import Model, ParamLogMixin


class ClassifierHead(nn.Module, ParamLogMixin):
    """Wraps any `Model` exposing `pool(input_ids, attention_mask)` with a linear classifier.

    Output triple `(logits, loss, info)` matches the `Model.forward` contract so
    the FT trainer's `_step` is interchangeable with the MLM trainer's.

    Attributes:
        model: the pretrained model whose backbone provides features.
        classifier: linear layer mapping pooled features to class logits.
    """

    def __init__(self, model: Model, num_classes: int, d_backbone: int) -> None:
        super().__init__()
        self.model = model
        self.num_classes = num_classes
        self.classifier = nn.Linear(d_backbone, num_classes)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
        pooled = self.model.pool(input_ids, attention_mask)
        logits = self.classifier(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return logits, loss, {}

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
