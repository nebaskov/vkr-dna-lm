from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from models.base import Tokenizer as BaseTokenizer

_VOCAB = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4, "PAD": 5, "MASK": 6}


class Tokenizer(BaseTokenizer):
    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.vocab: dict[str, int] = dict(_VOCAB)
        self.inverse: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = self.vocab["PAD"]
        self.unk_token_id = self.vocab["N"]
        self.mask_token_id = self.vocab["MASK"]
        self.bos_token_id = self.pad_token_id
        self.device = torch.device(device)

    def encode(self, seq: str) -> Tensor:
        ids = [self.vocab.get(ch, self.unk_token_id) for ch in seq.upper()]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def decode(self, ids: Tensor) -> str:
        return "".join(self.inverse[int(i)] for i in ids if int(i) < 5)

    def __len__(self) -> int:
        return len(self.vocab)

    def save(self, path: str | Path) -> None:
        return None

    def load(self, path: str | Path) -> None:
        return None
