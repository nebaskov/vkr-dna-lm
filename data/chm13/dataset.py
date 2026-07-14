from __future__ import annotations

import bisect
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from data.base import Dataset as BaseDataset

# Nurk 2022 -- T2T-CHM13 v2.0 reference genome (nurk2022t2t).


@dataclass(frozen=True)
class _Record:
    """Index entry for one FASTA contig — keeps the bytes on disk."""

    path: Path
    body_offset: int  # byte offset of the first sequence line
    total_bp: int
    line_bp: int  # bp per full line (canonical FASTA: 60 or 80)
    line_bytes: int  # bytes per full line including line separator


# CPU fallback: FASTA index scan operates on text; allow-listed in AGENTS.md.
def _index_fasta(path: Path) -> Iterator[_Record]:
    """Yield one `_Record` per `>header` block without loading the bp into memory."""
    body_offset: int | None = None
    total_bp = 0
    line_bp = 0
    line_bytes = 0
    with path.open("rb") as fh:
        offset_before_line = fh.tell()
        line = fh.readline()
        while line:
            if line.startswith(b">"):
                if body_offset is not None and total_bp > 0:
                    yield _Record(path, body_offset, total_bp, line_bp, line_bytes)
                body_offset = None
                total_bp = 0
                line_bp = 0
                line_bytes = 0
            else:
                stripped = line.rstrip(b"\r\n")
                if not stripped:
                    pass
                else:
                    if body_offset is None:
                        body_offset = offset_before_line
                        line_bp = len(stripped)
                        line_bytes = len(line)
                    total_bp += len(stripped)
            offset_before_line = fh.tell()
            line = fh.readline()
        if body_offset is not None and total_bp > 0:
            yield _Record(path, body_offset, total_bp, line_bp, line_bytes)


def _read_bp(rec: _Record, bp_start: int, length: int, pad_char: str) -> str:
    """Read `length` bp from `rec` starting at `bp_start`, padding with `pad_char` if past EOR."""
    bp_to_read = max(min(length, rec.total_bp - bp_start), 0)
    if bp_to_read == 0:
        return pad_char * length
    full_lines = bp_start // rec.line_bp
    rem = bp_start % rec.line_bp
    byte_start = rec.body_offset + full_lines * rec.line_bytes + rem
    overhead = rec.line_bytes - rec.line_bp
    needed = bp_to_read + (bp_to_read // max(rec.line_bp, 1) + 2) * overhead + 1
    with rec.path.open("rb") as fh:
        fh.seek(byte_start)
        raw = fh.read(needed)
    seq = raw.replace(b"\n", b"").replace(b"\r", b"").decode("ascii", errors="replace").upper()
    seq = seq[:bp_to_read]
    if len(seq) < length:
        seq = seq + pad_char * (length - len(seq))
    return seq


class Dataset(BaseDataset):
    """Streaming sliding-window dataset over CHM13 FASTA files.

    `load()` walks every FASTA once to build a small `(path, offset,
    length)` index; sample bytes stay on disk and are read per
    `__getitem__` call. Memory footprint is O(num_contigs), independent
    of corpus size and `num_workers`.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        fasta_paths: Iterable[str | Path] | None = None,
        seq_length: int = 1024,
        stride: int | None = None,
        pad_short: bool = False,
        pad_char: str = "N",
        download_if_missing: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.fasta_paths = [Path(p) for p in fasta_paths] if fasta_paths else []
        self.seq_length = int(seq_length)
        self.stride = int(stride) if stride is not None else self.seq_length
        self.pad_short = bool(pad_short)
        self.pad_char = pad_char
        self.download_if_missing = download_if_missing
        self._records: list[_Record] = []
        self._starts: list[int] = []
        self._nsamples: list[int] = []
        self._prepared = False

    def _find_fastas(self) -> list[Path]:
        if self.fasta_paths:
            return list(self.fasta_paths)
        if self.data_dir is None or not self.data_dir.exists():
            return []
        return sorted([*self.data_dir.glob("**/*.fa"), *self.data_dir.glob("**/*.fasta")])

    def _n_samples_for(self, length: int) -> int:
        if length < self.seq_length:
            return 1 if self.pad_short else 0
        return (length - self.seq_length) // self.stride + 1

    def load(self) -> None:
        if self.download_if_missing and self.data_dir is not None and not self._find_fastas():
            from data.chm13.download import download

            download(self.data_dir)
        self._records = [r for path in self._find_fastas() for r in _index_fasta(path)]
        self._starts = []
        self._nsamples = []
        cursor = 0
        for rec in self._records:
            n = self._n_samples_for(rec.total_bp)
            self._starts.append(cursor)
            self._nsamples.append(n)
            cursor += n
        self._prepared = True

    def stream_samples(self) -> Iterator[str]:
        if not self._records:
            self.load()
        for rec in self._records:
            if rec.total_bp < self.seq_length:
                if self.pad_short:
                    yield _read_bp(rec, 0, self.seq_length, self.pad_char)
                continue
            for start in range(0, rec.total_bp - self.seq_length + 1, self.stride):
                yield _read_bp(rec, start, self.seq_length, self.pad_char)

    def __len__(self) -> int:
        if not self._prepared or not self._starts:
            return 0
        return self._starts[-1] + self._nsamples[-1]

    def __getitem__(self, idx: int) -> str:
        if not self._prepared:
            raise RuntimeError("Dataset not prepared. Call load() first.")
        total = len(self)
        if idx < 0 or idx >= total:
            raise IndexError(idx)
        seq_i = max(bisect.bisect_right(self._starts, idx) - 1, 0)
        local = idx - self._starts[seq_i]
        rec = self._records[seq_i]
        if rec.total_bp < self.seq_length:
            return _read_bp(rec, 0, self.seq_length, self.pad_char)
        return _read_bp(rec, local * self.stride, self.seq_length, self.pad_char)
