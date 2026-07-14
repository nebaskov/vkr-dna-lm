"""Build training / validation DataLoaders from a single dataset.

Held-out validation is opt-in (`val_split == 0` → no val loader, early
stopping inert). When enabled, the split is deterministic via `seed`
so the same validation samples are used across resumes and reruns.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, random_split

CollateFn = Callable[[list[Any]], dict[str, torch.Tensor]]


def make_train_val_loaders(
    dataset: Dataset[Any],
    dataloader_cfg: DictConfig,
    collate_fn: CollateFn,
    val_split: float = 0.0,
    seed: int = 42,
) -> tuple[DataLoader[Any], DataLoader[Any] | None]:
    """Split `dataset` into train/val and instantiate their DataLoaders.

    `val_split == 0` → returns `(train_loader, None)` (no holdout; the
    trainer's eval loop and early-stop logic stay inert).
    `0 < val_split < 1` → carves off a random `val_split` fraction as
    val (deterministic under `seed`). The val loader is built from the
    same dataloader config with `shuffle=False` for stable metrics.
    """
    if val_split < 0.0 or val_split >= 1.0:
        raise ValueError(f"val_split must be in [0, 1); got {val_split}")
    if val_split == 0.0:
        return instantiate(dataloader_cfg, dataset=dataset, collate_fn=collate_fn), None
    n_total = len(dataset)  # type: ignore[arg-type]
    n_val = max(1, int(n_total * val_split))
    n_train = n_total - n_val
    if n_train <= 0:
        raise ValueError(f"val_split={val_split} leaves no training samples (n_total={n_total})")
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=gen)
    train_loader = instantiate(dataloader_cfg, dataset=train_ds, collate_fn=collate_fn)
    val_loader = instantiate(dataloader_cfg, dataset=val_ds, collate_fn=collate_fn, shuffle=False)
    return train_loader, val_loader
