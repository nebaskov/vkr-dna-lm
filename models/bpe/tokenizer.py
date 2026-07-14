from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from torch import Tensor

from models.base import Tokenizer as BaseTokenizer

_SPECIALS = ("<pad>", "<unk>", "<mask>", "<bos>")
_BASES = ("A", "C", "G", "T", "N")
# Chunk corpus into windows before passing to BpeTrainer: HF's default
# pre-tokeniser treats each iterator item as one "word", and word_freqs +
# pair_stats are O(word_len * corpus). Capping word length keeps the
# trainer at Rust speed (~min) instead of O(L) pure-Python.
_FIT_CHUNK = 256
# BpeTrainer holds per-pair counts in memory; on a 3 Gbp corpus chunked to
# 256 bp that exceeds available RAM (>200 GB observed). Subsample to a
# manageable slice — DNA BPE statistics plateau long before the full
# corpus is consumed.
_FIT_MAX_SAMPLES = 20000


# CPU fallback: BPE training operates on Python str — no GPU equivalent (AGENTS.md).
class Tokenizer(BaseTokenizer):
    def __init__(self, vocab_size: int = 1024, device: str | torch.device = "cpu") -> None:
        self.target_vocab_size = vocab_size
        self.device = torch.device(device)
        self.vocab: dict[str, int] = {tok: i for i, tok in enumerate((*_SPECIALS, *_BASES))}
        self.inverse: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = self.vocab["<pad>"]
        self.unk_token_id = self.vocab["<unk>"]
        self.mask_token_id = self.vocab["<mask>"]
        self.bos_token_id = self.vocab["<bos>"]
        self._hf: HFTokenizer | None = None

    def fit(self, dataset: object) -> None:
        seqs: Iterable[str]
        if hasattr(dataset, "stream_samples"):
            seqs = dataset.stream_samples()
        elif isinstance(dataset, Iterable):
            seqs = dataset
        else:
            raise TypeError(f"Cannot fit on {type(dataset)!r}")

        def chunked() -> Iterator[str]:
            for n, s in enumerate(seqs):
                if n >= _FIT_MAX_SAMPLES:
                    break
                u = s.upper()
                for i in range(0, len(u), _FIT_CHUNK):
                    yield u[i : i + _FIT_CHUNK]

        hf = HFTokenizer(BPE(unk_token="<unk>"))
        # tokenizers' Rust trainer has no type stubs.
        trainer: Any = BpeTrainer(  # type: ignore[no-untyped-call]
            vocab_size=self.target_vocab_size,
            special_tokens=list(_SPECIALS),
            initial_alphabet=list(_BASES),
            show_progress=False,
        )
        hf.train_from_iterator(chunked(), trainer=trainer)
        self._hf = hf
        self._sync_vocab()

    def _sync_vocab(self) -> None:
        assert self._hf is not None
        self.vocab = dict(self._hf.get_vocab())
        self.inverse = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = self.vocab["<pad>"]
        self.unk_token_id = self.vocab["<unk>"]
        self.mask_token_id = self.vocab["<mask>"]
        self.bos_token_id = self.vocab["<bos>"]

    def encode(self, seq: str) -> Tensor:
        seq = seq.upper()
        if self._hf is None:
            # Pre-fit fallback: char-level encode over the base alphabet so
            # Model can be instantiated + sanity-checked before training.
            ids = [self.vocab.get(c, self.unk_token_id) for c in seq]
        else:
            ids = self._hf.encode(seq, add_special_tokens=False).ids
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def decode(self, ids: Tensor) -> str:
        out: list[str] = []
        for i in ids:
            tok = self.inverse.get(int(i), "")
            if tok and tok not in _SPECIALS:
                out.append(tok)
        return "".join(out)

    def __len__(self) -> int:
        return len(self.vocab)

    def save(self, path: str | Path) -> None:
        if self._hf is None:
            raise RuntimeError("Nothing to save; tokenizer not fitted.")
        self._hf.save(str(path))

    def load(self, path: str | Path) -> None:
        self._hf = HFTokenizer.from_file(str(path))
        self._sync_vocab()
