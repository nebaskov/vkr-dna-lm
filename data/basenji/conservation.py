"""Optional phastCons / phyloP conservation reader.

Each DataLoader worker re-opens its own BigWig handle — clear ``_handle``
inside ``worker_init_fn`` to avoid sharing an open file descriptor across
processes (same pattern as ``Dataset`` for its FASTA handle).

pyBigWig is an optional dependency: importing this module succeeds without
it, but constructing ``BigWigConservation`` raises ``ImportError`` until
``pip install pyBigWig`` is run.
"""

# Siepel 2005 -- phastCons evolutionarily conserved elements (siepel2005phastcons)

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch


class BigWigConservation:
    """Per-position conservation track from a BigWig file.

    Returns a ``[L]`` float32 tensor of values in ``[0, 1]``.
    Missing or NaN positions → 0.0 (non-conserved): most uncovered positions
    are in repetitive or gap regions, so no conservation pressure is the
    correct default.
    """

    def __init__(self, bigwig_path: str | Path, clamp: bool = True) -> None:
        self.bigwig_path = str(bigwig_path)
        self.clamp = clamp
        self._handle: Any = None

    @property
    def handle(self) -> Any:
        if self._handle is None:
            try:
                import pyBigWig
            except ImportError as exc:
                raise ImportError(
                    "BigWigConservation requires pyBigWig: `pip install pyBigWig`."
                ) from exc
            self._handle = pyBigWig.open(self.bigwig_path)
        return self._handle

    def get(self, chrom: str, start: int, end: int) -> torch.Tensor:
        L = end - start
        if L <= 0:
            return torch.empty(0, dtype=torch.float32)
        values = self.handle.values(chrom, int(start), int(end), numpy=False)
        out = torch.tensor(
            [0.0 if (v is None or math.isnan(v)) else float(v) for v in values],
            dtype=torch.float32,
        )
        if self.clamp:
            out = out.clamp(0.0, 1.0)
        return out

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
