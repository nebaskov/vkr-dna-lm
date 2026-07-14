from __future__ import annotations

from utils.finetune_data import FineTuneDataset, carve_val


def test_finetune_dataset_basic() -> None:
    ds = FineTuneDataset([("ACGT", 0), ("TTTT", 1), ("AAAA", 0)], max_seq_length=4)
    assert len(ds) == 3
    seq, lab = ds[1]
    assert seq == "TTTT"
    assert lab == 1


def test_finetune_dataset_truncates() -> None:
    ds = FineTuneDataset([("ACGTACGT", 1)], max_seq_length=3)
    seq, _ = ds[0]
    assert seq == "ACG"


def test_carve_val_proportions_and_disjoint() -> None:
    records = [(f"S{i}", i % 2) for i in range(100)]
    train, val = carve_val(records, val_split=0.2, seed=0)
    assert len(val) == 20
    assert len(train) == 80
    assert {r[0] for r in train}.isdisjoint({r[0] for r in val})


def test_carve_val_seeded() -> None:
    records = [(f"S{i}", i % 2) for i in range(50)]
    a = carve_val(records, val_split=0.2, seed=42)
    b = carve_val(records, val_split=0.2, seed=42)
    assert a == b
