"""Supervised collator for FT — produces class labels, not MLM token labels.

# Schiff 2024 -- Caduceus full FT (schiff2024caduceus)
"""

from __future__ import annotations

import torch
from loguru import logger
from models.base import Tokenizer
from torch import Tensor


class Collator:
    """Batches `(seq, label)` tuples into `{input_ids, attention_mask, labels}`."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        max_seq_length: int = 1024,
        device: str | torch.device = "cuda",
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        requested = torch.device(device)
        if requested.type == "cuda" and not torch.cuda.is_available():
            logger.warning(f"cuda requested but unavailable; falling back to cpu (was {device})")
            self.device = torch.device("cpu")
        else:
            self.device = requested

    def __call__(self, batch: list[tuple[str, int]]) -> dict[str, Tensor]:
        encoded = [self.tokenizer.encode(seq[: self.max_seq_length]) for seq, _ in batch]
        max_len = max(int(t.shape[0]) for t in encoded)
        input_ids = torch.full(
            (len(batch), max_len),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.bool, device=self.device)
        for i, ids in enumerate(encoded):
            n = int(ids.shape[0])
            input_ids[i, :n] = ids.to(self.device, non_blocking=True)
            attention_mask[i, :n] = True
        labels = torch.tensor([y for _, y in batch], dtype=torch.long, device=self.device)
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
