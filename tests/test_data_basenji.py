from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from data.basenji import Dataset


class _FakeFasta:
    def __init__(self, seqs: dict[str, str]) -> None:
        self._seqs = seqs

    def __getitem__(self, chrom: str) -> Any:
        return _FakeContig(self._seqs[chrom])


class _FakeContig:
    def __init__(self, seq: str) -> None:
        self._seq = seq

    def __len__(self) -> int:
        return len(self._seq)

    def __getitem__(self, key: slice) -> Any:
        return _FakeSlice(self._seq[key])


class _FakeSlice:
    def __init__(self, seq: str) -> None:
        self._seq = seq

    def __str__(self) -> str:
        return self._seq


def _setup(tmp_path: Path) -> Dataset:
    seqs = {"chr1": "ACGT" * 64, "chr2": "AAAA" * 32}
    bed = tmp_path / "split.bed"
    bed.write_text("chr1\t0\t128\ttrain\nchr2\t0\t64\ttrain\n")
    fasta = tmp_path / "fa.fa"
    fasta.write_text("")  # presence-only — real reads stubbed
    ds = Dataset(
        data_dir=tmp_path,
        split="train",
        seq_length=32,
        fasta_name="fa.fa",
        bed_name="split.bed",
    )
    ds.load()
    ds._fasta = _FakeFasta(seqs)
    return ds


def test_load_indexes_intervals(tmp_path: Path) -> None:
    ds = _setup(tmp_path)
    # chr1 (128 bp / 32) = 4 chunks + chr2 (64 / 32) = 2 chunks = 6 total
    assert len(ds) == 6


def test_getitem_returns_string(tmp_path: Path) -> None:
    ds = _setup(tmp_path)
    seq = ds[0]
    assert isinstance(seq, str)
    assert len(seq) == ds.seq_length
    assert set(seq) <= set("ACGT")


def test_stream_samples_yields_all(tmp_path: Path) -> None:
    ds = _setup(tmp_path)
    assert sum(1 for _ in ds.stream_samples()) == len(ds)


def test_load_without_bed_raises(tmp_path: Path) -> None:
    ds = Dataset(data_dir=tmp_path, split="train", seq_length=32)
    with pytest.raises(FileNotFoundError):
        ds.load()
