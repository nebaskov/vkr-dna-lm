r"""Plan T3 — post-hoc biological interpretation of assembled tokens.

Loads a trained recursive checkpoint, tokenizes one or more FASTA contigs in
8192-bp windows, collects the per-span genomic ranges, and reports:

  T3.1  Span-length distribution conditioned on region label
        (the user supplies a 4-column TSV: chrom, start, end, label).
        Output: per-label length statistics + Mann-Whitney U of the
        first label-pair (e.g. "promoter" vs "intron").

  T3.2  Spearman rho between span length and phastCons conservation
        (optional; requires `pyBigWig`).

Usage:
    uv run python tools/span_analysis.py \
        --run outputs/runs/2026-05-22_15-43-01_recursive \
        --fasta /opt/data/chm13/chr8.fa \
        --annotations /opt/biology/chr8_regions.tsv \
        --out outputs/runs/<run_id>/artifacts/span_dist/

This is the analysis CLI behind the thesis chapter 3 `sec:ablations-plan`
Tier 3 hypotheses (Frankish 2019 -- GENCODE, frankishGENCODE2019; ENCODE
2024 cCREs registry, encodeExpandedRegistry2024; Rauluseviciute 2024 --
JASPAR, rauluseviciuteJASPAR2024; Siepel 2005 -- phastCons,
siepelEvolutionarilyConservedElements2005).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import numpy.typing as npt
import torch
from hydra.utils import instantiate
from loguru import logger
from omegaconf import OmegaConf
from torch import Tensor, nn
from utils.paths import register_resolvers

register_resolvers(REPO_ROOT)

_DEFAULT_WINDOW = 8192


@dataclass(frozen=True)
class Span:
    """One assembled token's genomic location and bp length."""

    chrom: str
    start: int  # 0-based inclusive
    end: int  # 0-based inclusive
    length: int


def read_fasta(path: Path) -> dict[str, str]:
    """Tiny FASTA reader — returns {contig_name: sequence}. Memory-resident.

    CPU fallback: text I/O, allow-listed in AGENTS.md.
    """
    seqs: dict[str, list[str]] = {}
    current: str | None = None
    with path.open() as fh:
        for line in fh:
            line = line.rstrip()
            if not line:
                continue
            if line.startswith(">"):
                current = line[1:].split()[0]
                seqs[current] = []
                continue
            if current is not None:
                seqs[current].append(line.upper())
    return {name: "".join(parts) for name, parts in seqs.items()}


def read_annotations(path: Path) -> dict[str, list[tuple[int, int, str]]]:
    """Read a 4-column TSV (chrom, start, end, label) into per-chrom intervals.

    Lines starting with `#` are skipped. Coordinates are 0-based half-open
    (BED convention).
    """
    by_chrom: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    with path.open() as fh:
        for line in fh:
            line = line.rstrip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 4:
                continue
            chrom, start_s, end_s, label = fields[0], fields[1], fields[2], fields[3]
            by_chrom[chrom].append((int(start_s), int(end_s), label))
    # Sort each chrom's intervals by start for the linear-sweep classifier.
    return {c: sorted(ivs) for c, ivs in by_chrom.items()}


def _paint_chrom(
    intervals: list[tuple[int, int, str]], size: int, label_ids: dict[str, int]
) -> npt.NDArray[np.int32]:
    """Rasterise per-bp label ids for one chromosome.

    Returns an int32 array of length `size` where each position holds the
    label id of the covering interval (0 = 'background'). Intervals are
    painted in sorted-start order; later (downstream) intervals overwrite
    earlier ones on overlap — overlaps are a small minority in the ENCODE
    cCRE registry, so the painted array reproduces max-bp-overlap labelling
    for the dominant non-overlapping case.

    CPU fallback: post-hoc interval rasterisation, not model compute.
    """
    lab = np.zeros(size, dtype=np.int32)  # 0 == background
    for start, end, label in intervals:
        s = max(0, start)
        e = min(size, end)  # BED half-open [start, end)
        if e <= s:
            continue
        lab[s:e] = label_ids[label]
    return lab


def classify_spans(
    spans: list[Span],
    annotations: dict[str, list[tuple[int, int, str]]],
) -> list[str]:
    """Label every span by the largest-bp-overlap annotation (vectorised).

    Replaces the O(spans * intervals) per-span scan with a per-chrom per-bp
    raster (`_paint_chrom`) plus a mode over each span's slice. A span is
    'background' when no annotated interval covers the majority of its bp.
    """
    # Stable label-id table shared across chroms (0 reserved for background).
    label_ids: dict[str, int] = {"background": 0}
    for ivs in annotations.values():
        for _, _, label in ivs:
            if label not in label_ids:
                label_ids[label] = len(label_ids)
    id2label = {v: k for k, v in label_ids.items()}

    # Per-chrom raster, sized to cover both annotations and spans.
    span_max_end: dict[str, int] = defaultdict(int)
    for sp in spans:
        span_max_end[sp.chrom] = max(span_max_end[sp.chrom], sp.end)
    rasters: dict[str, npt.NDArray[np.int32]] = {}
    for chrom, ivs in annotations.items():
        ann_max = max((e for _, e, _ in ivs), default=0)
        size = max(ann_max, span_max_end.get(chrom, 0)) + 1
        rasters[chrom] = _paint_chrom(ivs, size, label_ids)

    out: list[str] = []
    for sp in spans:
        raster = rasters.get(sp.chrom)
        if raster is None:
            out.append("background")
            continue
        seg = raster[sp.start : sp.end + 1]
        # mode of the per-bp ids == label with the largest bp overlap
        counts = np.bincount(seg)
        out.append(id2label[int(counts.argmax())])
    return out


@torch.no_grad()
def collect_spans(
    model: nn.Module,
    seqs: dict[str, str],
    window: int = _DEFAULT_WINDOW,
    device: torch.device | None = None,
) -> list[Span]:
    """Slide a `window`-bp window over each contig, tokenize, collect spans.

    Returns absolute-coordinate spans concatenated across contigs. Drops the
    trailing remainder when shorter than `window` (matches chm13 dataset's
    default `pad_short=False`).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = cast(Any, model).tokenizer
    spans: list[Span] = []
    for chrom, seq in seqs.items():
        for ofs in range(0, len(seq) - window + 1, window):
            chunk = seq[ofs : ofs + window]
            ids = cast(Tensor, tokenizer.encode(chunk)).unsqueeze(0).to(device)
            out = tokenizer(ids, merge=True)
            starts = cast(Tensor, out["starts"])[0].tolist()
            ends = cast(Tensor, out["ends"])[0].tolist()
            valid = int(cast(Tensor, out["lengths"])[0].item())
            for i in range(valid):
                s, e = int(starts[i]), int(ends[i])
                spans.append(Span(chrom=chrom, start=ofs + s, end=ofs + e, length=e - s + 1))
    return spans


def save_spans(spans: list[Span], path: Path) -> None:
    """Persist spans to an `.npz` so the GPU tokenisation pass runs only once.

    CPU fallback: artefact serialisation, not model compute.
    """
    chroms = np.array([sp.chrom for sp in spans])
    starts = np.fromiter((sp.start for sp in spans), dtype=np.int64, count=len(spans))
    ends = np.fromiter((sp.end for sp in spans), dtype=np.int64, count=len(spans))
    np.savez_compressed(path, chrom=chroms, start=starts, end=ends)


def load_spans(path: Path) -> list[Span]:
    """Reload spans saved by `save_spans`."""
    data = np.load(path, allow_pickle=False)
    chroms, starts, ends = data["chrom"], data["start"], data["end"]
    return [
        Span(chrom=str(c), start=int(s), end=int(e), length=int(e) - int(s) + 1)
        for c, s, e in zip(chroms, starts, ends, strict=True)
    ]


def length_stats_by_label(
    spans: list[Span],
    labels: list[str],
) -> dict[str, dict[str, float]]:
    """Group spans by their precomputed label and summarise lengths.

    Returns {label: {mean, median, count, std}}. `labels[i]` is the dominant
    annotation label of `spans[i]` (see `classify_spans`).
    """
    by_label: dict[str, list[int]] = defaultdict(list)
    for sp, label in zip(spans, labels, strict=True):
        by_label[label].append(sp.length)
    out: dict[str, dict[str, float]] = {}
    for label, lens in by_label.items():
        n = len(lens)
        mean = sum(lens) / n
        median = sorted(lens)[n // 2]
        var = sum((x - mean) ** 2 for x in lens) / n
        out[label] = {
            "count": float(n),
            "mean": float(mean),
            "median": float(median),
            "std": float(var**0.5),
        }
    return out


def mannwhitney_first_two(
    spans: list[Span],
    labels: list[str],
    label_a: str,
    label_b: str,
) -> dict[str, Any] | None:
    """Mann-Whitney U for span lengths between two labels. None if either empty."""
    a_lens: list[int] = []
    b_lens: list[int] = []
    for sp, label in zip(spans, labels, strict=True):
        if label == label_a:
            a_lens.append(sp.length)
        elif label == label_b:
            b_lens.append(sp.length)
    if not a_lens or not b_lens:
        return None
    from scipy import stats

    result = stats.mannwhitneyu(a_lens, b_lens, alternative="two-sided")
    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_a": len(a_lens),
        "n_b": len(b_lens),
        "U": float(result.statistic),
        "p_value": float(result.pvalue),
    }


def mannwhitney_pairs(
    spans: list[Span],
    labels: list[str],
    pairs: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Run `mannwhitney_first_two` for several (label_a, label_b) pairs.

    Skips pairs where either group is empty. Used to support the thesis
    Chapter 3 T3.1 hypothesis with several regulatory-vs-background
    comparisons in one pass (PLS vs background, dELS vs background,
    PLS vs dELS, etc.).
    """
    out: list[dict[str, Any]] = []
    for a, b in pairs:
        res = mannwhitney_first_two(spans, labels, a, b)
        if res is not None:
            out.append(res)
    return out


def lengths_by_label(
    spans: list[Span],
    labels: list[str],
) -> dict[str, npt.NDArray[np.int64]]:
    """Group span lengths into per-label int64 arrays — input for the violin plot."""
    by_label: dict[str, list[int]] = defaultdict(list)
    for sp, label in zip(spans, labels, strict=True):
        by_label[label].append(sp.length)
    return {label: np.asarray(lens, dtype=np.int64) for label, lens in by_label.items()}


def phastcons_spearman(spans: list[Span], bigwig_path: Path) -> dict[str, float]:
    """Per-span mean phastCons → Spearman rho vs span length.

    Requires pyBigWig (not in pyproject by default). Raises with a hint if
    missing.
    """
    try:
        import pyBigWig
    except ImportError as e:
        raise RuntimeError("phastCons analysis needs pyBigWig: `uv pip install pyBigWig`") from e
    from scipy import stats

    bw = pyBigWig.open(str(bigwig_path))
    try:
        cons: list[float] = []
        lens: list[int] = []
        for sp in spans:
            try:
                v = bw.stats(sp.chrom, sp.start, sp.end + 1, type="mean")
            except RuntimeError:
                continue
            if v is None or v[0] is None:
                continue
            cons.append(float(v[0]))
            lens.append(sp.length)
    finally:
        bw.close()
    if len(cons) < 8:
        return {"n": float(len(cons)), "rho": float("nan"), "p_value": float("nan")}
    res = stats.spearmanr(cons, lens)
    return {"n": float(len(cons)), "rho": float(res.correlation), "p_value": float(res.pvalue)}


def _load_model(run_dir: Path, ckpt_name: str) -> nn.Module:
    cfg = OmegaConf.load(run_dir / "config.yaml")
    model = cast(nn.Module, instantiate(cfg.model))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    ckpt: dict[str, Any] = torch.load(
        run_dir / "checkpoints" / ckpt_name, map_location=device, weights_only=False
    )
    model.load_state_dict(ckpt["model"])
    return model


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--fasta", required=True, type=Path)
    p.add_argument(
        "--annotations", type=Path, default=None, help="4-col TSV (chrom, start, end, label)"
    )
    p.add_argument("--phastcons", type=Path, default=None, help="bigWig with per-bp conservation")
    p.add_argument("--out", type=Path, required=True, help="output dir for JSON results")
    p.add_argument("--window", type=int, default=_DEFAULT_WINDOW)
    p.add_argument(
        "--label-pair",
        nargs=2,
        default=("promoter", "intron"),
        help="two labels for the Mann-Whitney U comparison (single-pair shorthand)",
    )
    p.add_argument(
        "--pairs",
        type=str,
        default=None,
        help="comma-separated A:B pairs for Mann-Whitney U "
        "(e.g. 'PLS:background,dELS:background,PLS:dELS'). Overrides --label-pair.",
    )
    p.add_argument(
        "--save-lengths",
        action="store_true",
        help="dump per-label span lengths as <out>/lengths_by_label.npz "
        "for downstream plotting (tools/plot_spans.py).",
    )
    p.add_argument(
        "--spans-cache",
        type=Path,
        default=None,
        help="npz path to cache/reuse collected spans (skips the GPU pass on reuse). "
        "Defaults to <out>/spans.npz",
    )
    args = p.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.spans_cache or (args.out / "spans.npz")

    if cache.exists():
        spans = load_spans(cache)
        logger.info(f"loaded {len(spans)} cached spans from {cache} (skipped GPU pass)")
    else:
        model = _load_model(args.run, args.ckpt)
        logger.info(f"loaded model from {args.run}/checkpoints/{args.ckpt}")
        seqs = read_fasta(args.fasta)
        logger.info(
            f"loaded fasta with {len(seqs)} contig(s); "
            f"total bp = {sum(len(s) for s in seqs.values())}"
        )
        spans = collect_spans(model, seqs, window=args.window)
        logger.info(f"collected {len(spans)} spans")
        save_spans(spans, cache)
        logger.info(f"cached spans → {cache}")

    result: dict[str, Any] = {"n_spans": len(spans), "window": args.window}

    if args.annotations is not None:
        ann = read_annotations(args.annotations)
        labels = classify_spans(spans, ann)
        logger.info("classified spans by annotation label")
        result["t3_1_length_by_label"] = length_stats_by_label(spans, labels)
        if args.pairs:
            pairs = [tuple(p.split(":", 1)) for p in args.pairs.split(",")]
            pairs_typed: list[tuple[str, str]] = [(a, b) for a, b in pairs]
            result["t3_1_mannwhitney"] = mannwhitney_pairs(spans, labels, pairs_typed)
        else:
            u_test = mannwhitney_first_two(spans, labels, args.label_pair[0], args.label_pair[1])
            if u_test is not None:
                result["t3_1_mannwhitney"] = u_test
        if args.save_lengths:
            lens = lengths_by_label(spans, labels)
            lens_path = args.out / "lengths_by_label.npz"
            np.savez_compressed(str(lens_path), **cast(dict[str, Any], lens))
            logger.info(f"wrote {lens_path}")

    if args.phastcons is not None:
        result["t3_2_phastcons_spearman"] = phastcons_spearman(spans, args.phastcons)

    out_path = args.out / "span_analysis.json"
    out_path.write_text(json.dumps(result, indent=2))
    logger.info(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
