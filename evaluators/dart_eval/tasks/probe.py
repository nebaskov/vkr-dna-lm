"""Shared helpers for DART-Eval's supervised, h5-packaged tasks (3 and 4).

# Patel 2024 -- DART-Eval probed-tier evaluation (patel2024dart). Tasks 3 and 4
# ship one-hot sequences + targets in a single `data.h5` and have no zero-shot
# variant in the paper — they are evaluated only in the probed / fine-tuned
# tiers. Here they are scored by a linear probe on mean-pooled model embeddings,
# the codebase's frozen-embedding probe protocol (as used for BEND).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from loguru import logger
from models.base import Model

_BASES = np.array(["A", "C", "G", "T"])
_LOG_EVERY = 2000  # sequences between progress lines while embedding


def decode_onehot(onehot: Any) -> str:
    """`(L, 4)` one-hot rows → an ACGT string (all-zero columns decode to 'A')."""
    return "".join(_BASES[np.asarray(onehot).argmax(axis=1)])


def subsample_indices(n: int, cap: int | None, seed: int = 0) -> Any:
    """Sorted random row indices — `cap` of `n` (all of them if `cap` is None/≥n)."""
    if cap is None or cap >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=cap, replace=False))


@torch.no_grad()
def embed_sequences(model: Model, seqs: list[str], tag: str) -> Any:
    """Mean-pooled embedding per sequence → float array `(len(seqs), d_backbone)`."""
    feats: list[Any] = []
    t0 = time.perf_counter()
    for i, seq in enumerate(seqs, 1):
        feats.append(model.embed_tokens(seq).mean(dim=0).cpu().numpy())
        if i % _LOG_EVERY == 0:
            elapsed = time.perf_counter() - t0
            logger.info(
                f"{tag} | embedded {i}/{len(seqs)} elapsed={elapsed:.1f}s rate={i / elapsed:.1f}/s"
            )
    return np.stack(feats)
