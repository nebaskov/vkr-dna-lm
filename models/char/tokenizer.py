from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from models.base import Tokenizer as BaseTokenizer

_VOCAB = {
    "<pad>": 0,
    "<unk>": 1,
    "<mask>": 2,
    "<bos>": 3,
    "A": 4,
    "C": 5,
    "G": 6,
    "T": 7,
    "N": 8,
}


class Tokenizer(BaseTokenizer):
    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.vocab = dict(_VOCAB)
        self.inverse = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = self.vocab["<pad>"]
        self.unk_token_id = self.vocab["<unk>"]
        self.mask_token_id = self.vocab["<mask>"]
        self.bos_token_id = self.vocab["<bos>"]
        self.device = torch.device(device)

    def encode(self, seq: str) -> Tensor:
        ids = [self.vocab.get(ch, self.unk_token_id) for ch in seq.upper()]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def decode(self, ids: Tensor) -> str:
        # CPU fallback: scalar-by-scalar string render — final-output formatting.
        return "".join(self.inverse[int(i)] for i in ids if int(i) >= 4)

    def __len__(self) -> int:
        return len(self.vocab)

    def save(self, path: str | Path) -> None:
        return None

    def load(self, path: str | Path) -> None:
        return None
