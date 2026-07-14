from __future__ import annotations

from typing import Any

import torch
from loguru import logger
from models.base import Tokenizer
from torch import Tensor

# Schiff 2024 -- Caduceus RC-aug for DNA (schiff2024caduceus)
_RC_MAP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _reverse_complement(seq: str) -> str:
    return seq.translate(_RC_MAP)[::-1]


# Devlin 2019 -- BERT MLM (devlin2019bert): 15% mask, 80% [MASK], 10% random, 10% unchanged.
class MLMCollator:
    def __init__(
        self,
        tokenizer: Tokenizer,
        mask_prob: float = 0.15,
        mask_replace: float = 0.8,
        random_replace: float = 0.1,
        rc_aug_prob: float = 0.0,
        device: str | torch.device = "cuda",
    ) -> None:
        self.tokenizer = tokenizer
        self.mask_prob = mask_prob
        self.mask_replace = mask_replace
        self.random_replace = random_replace
        self.rc_aug_prob = rc_aug_prob
        requested = torch.device(device)
        if requested.type == "cuda" and not torch.cuda.is_available():
            logger.warning(f"cuda requested but unavailable; falling back to cpu (was {device})")
            self.device = torch.device("cpu")
        else:
            self.device = requested

    def __call__(self, batch: list[str] | list[dict[str, Any]]) -> dict[str, Tensor]:
        conservations: list[Tensor] | None = None
        seqs: list[str]
        if batch and isinstance(batch[0], dict):
            dicts: list[dict[str, Any]] = batch  # type: ignore[assignment]
            conservations = [item["conservation"] for item in dicts]
            seqs = [item["seq"] for item in dicts]
        else:
            seqs = batch  # type: ignore[assignment]
        if self.rc_aug_prob > 0.0:
            flips = torch.rand(len(seqs)) < self.rc_aug_prob
            seqs = [
                _reverse_complement(s) if bool(f) else s for s, f in zip(seqs, flips, strict=True)
            ]
        encoded = [self.tokenizer.encode(seq) for seq in seqs]
        max_len = max(int(t.shape[0]) for t in encoded)
        input_ids = torch.full(
            (len(encoded), max_len),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.zeros((len(encoded), max_len), dtype=torch.bool, device=self.device)
        for i, ids in enumerate(encoded):
            n = int(ids.shape[0])
            input_ids[i, :n] = ids.to(self.device, non_blocking=True)
            attention_mask[i, :n] = True

        labels = input_ids.clone()
        prob = torch.full(input_ids.shape, self.mask_prob, device=self.device)
        prob.masked_fill_(~attention_mask, 0.0)
        masked = torch.bernoulli(prob).bool()
        labels[~masked] = -100

        replace_mask = (
            torch.bernoulli(
                torch.full(input_ids.shape, self.mask_replace, device=self.device)
            ).bool()
            & masked
        )
        replace_random = (
            torch.bernoulli(
                torch.full(
                    input_ids.shape,
                    self.random_replace / max(1.0 - self.mask_replace, 1e-6),
                    device=self.device,
                )
            ).bool()
            & masked
            & ~replace_mask
        )

        input_ids[replace_mask] = self.tokenizer.mask_token_id
        random_ids = torch.randint(
            4, len(self.tokenizer), input_ids.shape, dtype=torch.long, device=self.device
        )
        input_ids[replace_random] = random_ids[replace_random]

        result: dict[str, Tensor] = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
        if conservations is not None:
            max_len = max(int(c.shape[0]) for c in conservations)
            cons_batch = torch.zeros(len(conservations), max_len, dtype=torch.float32)
            for i, c in enumerate(conservations):
                n = int(c.shape[0])
                cons_batch[i, :n] = c
            result["conservation"] = cons_batch.to(self.device)
        return result
