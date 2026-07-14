"""Unit tests for the T3 span-analysis helpers.

These exercise the pure helpers (label classification, length stats, MWU)
on synthetic spans + annotations — no checkpoint, no FASTA, no bigWig.
"""

from __future__ import annotations

import pytest
from tools.span_analysis import (
    Span,
    classify_spans,
    length_stats_by_label,
    lengths_by_label,
    load_spans,
    mannwhitney_first_two,
    mannwhitney_pairs,
    read_annotations,
    save_spans,
)


def test_classify_spans_picks_dominant():
    # BED half-open: promoter [0,10), enhancer [12,20).
    annotations = {"chr1": [(0, 10, "promoter"), (12, 20, "enhancer")]}
    sp = Span(chrom="chr1", start=5, end=15, length=11)
    # promoter bp in [5,15] = positions 5..9 (5 bp); enhancer = 12..15 (4 bp).
    assert classify_spans([sp], annotations) == ["promoter"]


def test_classify_spans_background_when_no_overlap():
    annotations = {"chr1": [(100, 200, "promoter")]}
    sp = Span(chrom="chr1", start=5, end=15, length=11)
    assert classify_spans([sp], annotations) == ["background"]


def test_classify_spans_unknown_chrom_is_background():
    annotations = {"chr1": [(0, 50, "promoter")]}
    sp = Span(chrom="chrX", start=0, end=10, length=11)
    assert classify_spans([sp], annotations) == ["background"]


def test_length_stats_by_label_groups_correctly():
    annotations = {"chr1": [(0, 50, "promoter")]}
    spans = [
        Span(chrom="chr1", start=0, end=4, length=5),
        Span(chrom="chr1", start=10, end=14, length=5),
        Span(chrom="chr1", start=100, end=109, length=10),
    ]
    labels = classify_spans(spans, annotations)
    stats = length_stats_by_label(spans, labels)
    assert set(stats.keys()) == {"promoter", "background"}
    assert stats["promoter"]["count"] == 2
    assert stats["promoter"]["mean"] == pytest.approx(5.0)
    assert stats["background"]["count"] == 1
    assert stats["background"]["mean"] == pytest.approx(10.0)


def test_mannwhitneyu_runs_when_both_groups_non_empty():
    annotations = {"chr1": [(0, 50, "promoter"), (100, 150, "intron")]}
    spans = [
        Span(chrom="chr1", start=0, end=2, length=3),
        Span(chrom="chr1", start=10, end=12, length=3),
        Span(chrom="chr1", start=100, end=109, length=10),
        Span(chrom="chr1", start=120, end=129, length=10),
    ]
    labels = classify_spans(spans, annotations)
    res = mannwhitney_first_two(spans, labels, "promoter", "intron")
    assert res is not None
    assert res["n_a"] == 2
    assert res["n_b"] == 2
    assert 0 <= res["p_value"] <= 1


def test_mannwhitneyu_returns_none_when_one_group_empty():
    annotations = {"chr1": [(0, 50, "promoter")]}
    spans = [Span(chrom="chr1", start=0, end=4, length=5)]
    labels = classify_spans(spans, annotations)
    assert mannwhitney_first_two(spans, labels, "promoter", "intron") is None


def test_save_load_spans_roundtrip(tmp_path):
    spans = [
        Span(chrom="chr1", start=0, end=9, length=10),
        Span(chrom="chr8", start=100, end=142, length=43),
    ]
    p = tmp_path / "spans.npz"
    save_spans(spans, p)
    assert load_spans(p) == spans


def test_mannwhitney_pairs_skips_missing_groups():
    annotations = {"chr1": [(0, 50, "PLS"), (100, 150, "dELS")]}
    spans = [
        Span(chrom="chr1", start=0, end=2, length=3),
        Span(chrom="chr1", start=10, end=12, length=3),
        Span(chrom="chr1", start=100, end=109, length=10),
        Span(chrom="chr1", start=120, end=129, length=10),
    ]
    labels = classify_spans(spans, annotations)
    res = mannwhitney_pairs(
        spans, labels, [("PLS", "dELS"), ("PLS", "background"), ("CTCF-only", "background")]
    )
    pairs_present = {(r["label_a"], r["label_b"]) for r in res}
    assert ("PLS", "dELS") in pairs_present
    assert ("CTCF-only", "background") not in pairs_present  # CTCF-only had no spans


def test_lengths_by_label_returns_numpy_arrays():
    annotations = {"chr1": [(0, 50, "PLS")]}
    spans = [
        Span(chrom="chr1", start=0, end=4, length=5),
        Span(chrom="chr1", start=10, end=19, length=10),
        Span(chrom="chr1", start=100, end=109, length=10),
    ]
    labels = classify_spans(spans, annotations)
    lens = lengths_by_label(spans, labels)
    assert set(lens.keys()) == {"PLS", "background"}
    assert sorted(lens["PLS"].tolist()) == [5, 10]
    assert lens["background"].tolist() == [10]


def test_read_annotations_parses_tsv(tmp_path):
    p = tmp_path / "anno.tsv"
    p.write_text(
        "# header line\nchr1\t0\t10\tpromoter\nchr1\t20\t30\tenhancer\nchr2\t0\t5\tintron\n"
    )
    parsed = read_annotations(p)
    assert set(parsed.keys()) == {"chr1", "chr2"}
    assert parsed["chr1"] == [(0, 10, "promoter"), (20, 30, "enhancer")]
    assert parsed["chr2"] == [(0, 5, "intron")]
