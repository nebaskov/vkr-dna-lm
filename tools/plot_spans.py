r"""Violin plot of span-length distribution by ENCODE cCRE label.

Consumes the `lengths_by_label.npz` produced by
`tools/span_analysis.py --save-lengths` and writes a single PDF figure
suitable for thesis inclusion (chapter 3 sec:ablations-results).

Usage:
    uv run python tools/plot_spans.py \
        --lengths outputs/runs/<run>/artifacts/span_dist/lengths_by_label.npz \
        --out     outputs/runs/<run>/artifacts/span_dist/span_lengths_violin.pdf

By default plots the standard cCRE label order
(PLS, pELS, dELS, CTCF-only, DNase-H3K4me3, background) and clips the
y-axis to the 1st--99th percentile to keep the violins readable.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

# ENCODE cCRE label set + background; order matches the thesis table.
_DEFAULT_ORDER = ("PLS", "pELS", "dELS", "CTCF-only", "DNase-H3K4me3", "background")


def _percentile_clip(
    arrs: list[npt.NDArray[np.int64]], lo: float, hi: float
) -> tuple[float, float]:
    """Return (ymin, ymax) at the requested percentiles, pooled across labels."""
    pool = np.concatenate(arrs) if arrs else np.array([0], dtype=np.int64)
    return float(np.percentile(pool, lo)), float(np.percentile(pool, hi))


def plot(
    lengths: dict[str, npt.NDArray[np.int64]],
    out: Path,
    order: tuple[str, ...] = _DEFAULT_ORDER,
    clip_lo: float = 1.0,
    clip_hi: float = 99.0,
) -> None:
    """Render a violin plot of span lengths per label and save to PDF/PNG."""
    import matplotlib  # CPU fallback: thesis figure rendering.

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [lab for lab in order if lab in lengths and lengths[lab].size > 0]
    extras = [lab for lab in lengths if lab not in order and lengths[lab].size > 0]
    labels_used = present + extras
    data = [lengths[lab] for lab in labels_used]

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    parts = ax.violinplot(data, showmedians=True, showextrema=False, widths=0.85)
    for body in cast(list[Any], parts["bodies"]):
        body.set_alpha(0.6)
    ax.set_xticks(range(1, len(labels_used) + 1))
    ax.set_xticklabels(labels_used, rotation=20, ha="right")
    ax.set_ylabel("Span length, bp")
    ymin, ymax = _percentile_clip(data, clip_lo, clip_hi)
    ax.set_ylim(max(0.0, ymin - 1), ymax + 1)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.6)

    counts = [f"n={len(arr):,}" for arr in data]
    for i, c in enumerate(counts, start=1):
        ax.annotate(
            c, xy=(i, ymin), xytext=(0, -22), textcoords="offset points", ha="center", fontsize=8
        )

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--order",
        type=str,
        default=",".join(_DEFAULT_ORDER),
        help="comma-separated label order on the x-axis",
    )
    p.add_argument("--clip-lo", type=float, default=1.0)
    p.add_argument("--clip-hi", type=float, default=99.0)
    args = p.parse_args(argv)

    npz = np.load(args.lengths, allow_pickle=False)
    lengths = {key: np.asarray(npz[key], dtype=np.int64) for key in npz.files}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(lengths, args.out, tuple(args.order.split(",")), args.clip_lo, args.clip_hi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
