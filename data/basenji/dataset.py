from __future__ import annotations

import bisect
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from data.base import Dataset as BaseDataset
from data.basenji.conservation import BigWigConservation

# Kelley 2020 -- Basenji2 sequence splits over hg38 (kelley2020basenji)


_RC_MAP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(seq: str) -> str:
    return seq.translate(_RC_MAP)[::-1]


@dataclass(frozen=True)
class _Interval:
    chrom: str
    start: int
    end: int


def _load_intervals(bed_path: Path, split: str) -> list[_Interval]:
    intervals: list[_Interval] = []
    with bed_path.open() as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            chrom, start, end, sp = parts[0], int(parts[1]), int(parts[2]), parts[3]
            if sp == split:
                intervals.append(_Interval(chrom, start, end))
    return intervals


class Dataset(BaseDataset):
    """Basenji-style sequence dataset over an indexed FASTA + BED4 split.

    Each BED interval is sub-divided into non-overlapping windows of
    `seq_length`; `__getitem__` returns either a plain DNA string (when
    `conservation_path` is None) or a dict ``{"seq": str, "conservation":
    Tensor}`` (when a phastCons / phyloP BigWig path is supplied).
    Bytes stay on disk via `pyfaidx`.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: Literal["train", "valid", "test"] = "train",
        seq_length: int = 1024,
        pad_char: str = "N",
        fasta_name: str = "hg38.ml.fa",
        bed_name: str = "sequences_human.bed",
        conservation_path: str | Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.seq_length = int(seq_length)
        self.pad_char = pad_char
        self.fasta_path = self.data_dir / fasta_name
        self.bed_path = self.data_dir / bed_name
        self._conservation_path = Path(conservation_path) if conservation_path else None
        self._intervals: list[_Interval] = []
        self._starts: list[int] = []
        self._nsamples: list[int] = []
        self._prepared = False
        self._fasta: object | None = None
        self._conservation: BigWigConservation | None = None

    def load(self) -> None:
        if not self.bed_path.exists():
            raise FileNotFoundError(
                f"BED split missing: {self.bed_path}. Run `python -m data.basenji.download`."
            )
        if not self.fasta_path.exists():
            raise FileNotFoundError(
                f"FASTA missing: {self.fasta_path}. Run `python -m data.basenji.download`."
            )
        self._intervals = _load_intervals(self.bed_path, self.split)
        cursor = 0
        for iv in self._intervals:
            length = max(1, iv.end - iv.start)
            n = max(1, length // self.seq_length)
            self._starts.append(cursor)
            self._nsamples.append(n)
            cursor += n
        self._prepared = True

    def _fasta_handle(self) -> object:
        if self._fasta is None:
            from pyfaidx import Fasta

            self._fasta = Fasta(str(self.fasta_path))
        return self._fasta

    def _conservation_handle(self) -> BigWigConservation:
        if self._conservation is None:
            self._conservation = BigWigConservation(self._conservation_path)  # type: ignore[arg-type]
        return self._conservation

    def _read_window(self, iv: _Interval, shift: int) -> str:
        fasta = self._fasta_handle()
        chrom_len = len(fasta[iv.chrom])  # type: ignore[index]
        length = iv.end - iv.start
        if length >= self.seq_length:
            start = iv.start + shift * self.seq_length
            end = start + self.seq_length
            if end > chrom_len:
                end = chrom_len
                start = max(0, end - self.seq_length)
        else:
            start = max(0, iv.start)
            end = min(chrom_len, iv.end)
        seq = str(fasta[iv.chrom][start:end]).upper()  # type: ignore[index]
        if len(seq) < self.seq_length:
            seq = seq + self.pad_char * (self.seq_length - len(seq))
        return seq

    def stream_samples(self) -> Iterator[str]:
        if not self._prepared:
            self.load()
        for i, iv in enumerate(self._intervals):
            for shift in range(self._nsamples[i]):
                yield self._read_window(iv, shift)

    def __len__(self) -> int:
        if not self._prepared or not self._starts:
            return 0
        return self._starts[-1] + self._nsamples[-1]

    def __getitem__(self, idx: int) -> Any:
        if not self._prepared:
            raise RuntimeError("Dataset not prepared. Call load() first.")
        total = len(self)
        if idx < 0 or idx >= total:
            raise IndexError(idx)
        seq_i = max(bisect.bisect_right(self._starts, idx) - 1, 0)
        iv = self._intervals[seq_i]
        local = idx - self._starts[seq_i]
        seq = self._read_window(iv, local)
        if self._conservation_path is None:
            return seq
        chrom_len_seq = len(seq.rstrip(self.pad_char)) or len(seq)
        start = iv.start + local * self.seq_length
        end = min(start + chrom_len_seq, iv.end)
        cons: torch.Tensor = self._conservation_handle().get(iv.chrom, start, end)
        if cons.shape[0] < self.seq_length:
            pad = torch.zeros(self.seq_length - cons.shape[0], dtype=torch.float32)
            cons = torch.cat([cons, pad])
        else:
            cons = cons[: self.seq_length]
        return {"seq": seq, "conservation": cons}
