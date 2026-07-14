from __future__ import annotations

import random
from pathlib import Path
from typing import ClassVar

import h5py
import numpy as np
import pytest
from evaluators.bend.tasks.chunked import ChunkedBendTask
from models.recursive import Model, Tokenizer

_CHROM = "chr1"
_REGION = 1024
_CHUNK = 64
_N_REGIONS = 8  # 6 train + 2 test


def _small_model() -> Model:
    tok = Tokenizer(
        d_tok=16, d_s=8, max_merge_ratio=0.30, target_tokens=32, max_len=128, window_size=64
    )
    return Model(tokenizer=tok, d_backbone=16, n_layer=1, n_head=2, max_len=128).eval()


def _write_fixture(root: Path, name: str, *, binned: bool) -> None:
    """Lay out data/<name>/{test.bed,test.hdf5} + data/genomes/test_genome.fa."""
    task_dir = root / "data" / name
    task_dir.mkdir(parents=True, exist_ok=True)
    (root / "data" / "genomes").mkdir(parents=True, exist_ok=True)

    rng = random.Random(0)
    genome = "".join(rng.choice("ACGT") for _ in range(_REGION * _N_REGIONS))
    fa = root / "data" / "genomes" / "test_genome.fa"
    fa.write_text(f">{_CHROM}\n" + "\n".join(genome[i : i + 80] for i in range(0, len(genome), 80)))

    bed = task_dir / "test.bed"
    n_chunks = _REGION // _CHUNK
    label_arrays: list[np.ndarray] = []
    lines = ["chromosome\tstart\tend\tsplit"]
    for r in range(_N_REGIONS):
        start = r * _REGION
        split = "test" if r >= _N_REGIONS - 2 else "train"
        lines.append(f"{_CHROM}\t{start}\t{start + _REGION}\t{split}")
        if binned:  # one binary label per CHUNK-bp bin
            label_arrays.append(np.array([c % 2 for c in range(n_chunks)], dtype=np.float64))
        else:  # per-nucleotide multi-class; chunk-majority cycles 0,1,2
            label_arrays.append(
                np.array([(p // _CHUNK) % 3 for p in range(_REGION)], dtype=np.float64)
            )
    bed.write_text("\n".join(lines) + "\n")

    with h5py.File(task_dir / "test.hdf5", "w") as fh:
        dt = h5py.special_dtype(vlen=np.dtype("float64"))
        ds = fh.create_dataset("labels", (_N_REGIONS,), dtype=dt)
        for i, arr in enumerate(label_arrays):
            ds[i] = arr


class _MccTask(ChunkedBendTask):
    name: ClassVar[str] = "chunk_mcc"
    BED_FILE: ClassVar[str] = "test.bed"
    HDF5_FILE: ClassVar[str] = "test.hdf5"
    GENOME_FILE: ClassVar[str] = "test_genome.fa"
    CHUNK: ClassVar[int] = _CHUNK
    METRIC: ClassVar[str] = "mcc"
    LABELS_BINNED: ClassVar[bool] = False


class _AuprcTask(ChunkedBendTask):
    name: ClassVar[str] = "chunk_auprc"
    BED_FILE: ClassVar[str] = "test.bed"
    HDF5_FILE: ClassVar[str] = "test.hdf5"
    GENOME_FILE: ClassVar[str] = "test_genome.fa"
    CHUNK: ClassVar[int] = _CHUNK
    METRIC: ClassVar[str] = "auprc"
    LABELS_BINNED: ClassVar[bool] = True


def test_chunked_mcc_task_runs(tmp_path: Path) -> None:
    _write_fixture(tmp_path, "chunk_mcc", binned=False)
    metrics = _MccTask(data_dir=tmp_path).evaluate(_small_model())
    assert set(metrics) == {"mcc"}
    assert -1.0 <= metrics["mcc"] <= 1.0


def test_chunked_auprc_task_runs(tmp_path: Path) -> None:
    _write_fixture(tmp_path, "chunk_auprc", binned=True)
    metrics = _AuprcTask(data_dir=tmp_path).evaluate(_small_model())
    assert set(metrics) == {"auprc"}
    assert 0.0 <= metrics["auprc"] <= 1.0


def test_chunked_missing_data_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _MccTask(data_dir=tmp_path).evaluate(_small_model())


def test_real_tasks_are_chunked_and_paper_aligned() -> None:
    from evaluators.bend.tasks import EnhancerAnnotation, GeneFinding

    assert GeneFinding.METRIC == "mcc"
    assert GeneFinding.N_CLASSES == 9
    assert not GeneFinding.LABELS_BINNED
    assert EnhancerAnnotation.METRIC == "auprc"
    assert EnhancerAnnotation.LABELS_BINNED
    assert frozenset({"part10"}) == EnhancerAnnotation.TEST_SPLITS
