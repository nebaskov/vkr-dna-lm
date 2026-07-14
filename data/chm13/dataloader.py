from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.utils.data import DataLoader

from data.base import Dataset


def build_dataloader(
    dataset: Dataset,
    collate_fn: Callable[[list[str]], Any] | None = None,
    batch_size: int = 64,
    num_workers: int = 4,
    shuffle: bool = True,
) -> DataLoader[str]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
