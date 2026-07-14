"""Smoke test for tools/plot_spans.py — exercises the violin renderer
on synthetic per-label arrays.

Pure-CPU figure-rendering test, allow-listed per AGENTS.md.
"""

from __future__ import annotations

import numpy as np
from tools.plot_spans import plot


def test_plot_writes_pdf(tmp_path):
    rng = np.random.default_rng(0)
    lengths = {
        "PLS": rng.integers(2, 12, size=300, dtype=np.int64),
        "dELS": rng.integers(4, 20, size=300, dtype=np.int64),
        "background": rng.integers(6, 30, size=600, dtype=np.int64),
    }
    out = tmp_path / "violin.pdf"
    plot(lengths, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_handles_extra_labels(tmp_path):
    lengths = {"unexpected_label": np.array([3, 4, 5], dtype=np.int64)}
    out = tmp_path / "violin.pdf"
    plot(lengths, out)
    assert out.exists()
