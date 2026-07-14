from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from utils.data import make_train_val_loaders


class _StrDataset(Dataset[str]):
    def __init__(self, n: int) -> None:
        self._items = [f"ACGT{i:04d}" for i in range(n)]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> str:
        return self._items[idx]


def _loader_cfg(batch_size: int = 4) -> OmegaConf:
    return OmegaConf.create(
        {
            "_target_": "torch.utils.data.DataLoader",
            "batch_size": batch_size,
            "num_workers": 0,
            "shuffle": True,
            "pin_memory": False,
        }
    )


def _identity_collate(batch: list[str]) -> dict[str, torch.Tensor]:
    return {"input_ids": torch.zeros(len(batch), dtype=torch.long)}


def test_val_split_zero_returns_none_val():
    train, val = make_train_val_loaders(_StrDataset(20), _loader_cfg(), _identity_collate, 0.0)
    assert val is None
    assert len(train.dataset) == 20  # type: ignore[arg-type]


def test_val_split_partitions_dataset():
    train, val = make_train_val_loaders(_StrDataset(100), _loader_cfg(), _identity_collate, 0.1)
    assert val is not None
    assert len(train.dataset) == 90  # type: ignore[arg-type]
    assert len(val.dataset) == 10  # type: ignore[arg-type]
    # val loader must not shuffle so metrics are comparable across iters
    assert val.batch_sampler.sampler.__class__.__name__ == "SequentialSampler"


def test_val_split_deterministic_under_seed():
    _a_train, a_val = make_train_val_loaders(
        _StrDataset(50), _loader_cfg(), _identity_collate, 0.2, seed=7
    )
    _b_train, b_val = make_train_val_loaders(
        _StrDataset(50), _loader_cfg(), _identity_collate, 0.2, seed=7
    )
    assert list(a_val.dataset.indices) == list(b_val.dataset.indices)  # type: ignore[union-attr]
    _c_train, c_val = make_train_val_loaders(
        _StrDataset(50), _loader_cfg(), _identity_collate, 0.2, seed=8
    )
    assert list(a_val.dataset.indices) != list(c_val.dataset.indices)  # type: ignore[union-attr]


def test_val_split_rejects_out_of_range():
    ds = _StrDataset(10)
    with pytest.raises(ValueError, match="val_split"):
        make_train_val_loaders(ds, _loader_cfg(), _identity_collate, 1.5)
    with pytest.raises(ValueError, match="val_split"):
        make_train_val_loaders(ds, _loader_cfg(), _identity_collate, -0.1)


def test_val_split_rejects_empty_train():
    with pytest.raises(ValueError, match="no training samples"):
        make_train_val_loaders(_StrDataset(1), _loader_cfg(), _identity_collate, 0.99)
