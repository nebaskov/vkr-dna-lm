"""Stream-friendly `Dataset` wrapping a benchmark task's labeled split for FT.

Reuses each task's existing `_load_split` / `_load` so the I/O code stays in one
place. Returned items are `(seq, label)` tuples; the FT collator (in
`trainers.finetune.collator`) tokenizes + pads them on the fly.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset


class FineTuneDataset(Dataset[tuple[str, int]]):
    """Wraps a `list[tuple[str, int]]` produced by a task loader."""

    def __init__(self, records: list[tuple[str, int]], max_seq_length: int) -> None:
        self.records = records
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        seq, label = self.records[idx]
        return seq[: self.max_seq_length], label


def task_train_split(task: Any) -> list[tuple[str, int]]:
    """Return a task's train split. Works for both `GenomicBenchmarksTask` and `NTTask`."""
    return task._load_split("train")  # type: ignore[no-any-return]


def task_test_split(task: Any) -> list[tuple[str, int]]:
    """Return a task's test split. Same protocol as `task_train_split`."""
    return task._load_split("test")  # type: ignore[no-any-return]


def carve_val(
    records: list[tuple[str, int]], val_split: float, seed: int = 0
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Random train/val carve."""
    g = torch.Generator().manual_seed(seed)
    n = len(records)
    n_val = max(1, round(n * val_split))
    perm = torch.randperm(n, generator=g).tolist()
    val_idx = set(perm[:n_val])
    train = [r for i, r in enumerate(records) if i not in val_idx]
    val = [records[i] for i in perm[:n_val]]
    return train, val
