from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from evaluators.dart_eval.tasks.task3_peak_classification import Task3PeakClassification
from evaluators.dart_eval.tasks.task4_chromatin_activity import Task4ChromatinActivity


def _tiny_model():
    from models.char import Model

    return Model(n_layer=1, n_head=2, n_embd=16, block_size=128)


def _onehot(rng: np.random.Generator, n: int, length: int) -> np.ndarray:
    return np.eye(4, dtype="uint8")[rng.integers(0, 4, size=(n, length))]


def _write_task3(root: Path) -> None:
    h5 = root / "synapse" / "task_3_peak_classification" / "data.h5"
    h5.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with h5py.File(h5, "w") as fh:
        for split, n in (("train", 48), ("test", 24)):
            grp = fh.create_group(split)
            grp.create_dataset("seqs", data=_onehot(rng, n, 64))
            grp.create_dataset("labels", data=rng.integers(0, 3, size=n).astype("uint8"))


def _write_task4(root: Path) -> None:
    h5 = root / "synapse" / "task_4_chromatin_activity" / "data.h5"
    h5.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with h5py.File(h5, "w") as fh:
        for cell in ("GM12878", "K562"):
            for split, n in (("train", 32), ("test", 16)):
                grp = fh.create_group(f"{cell}/{split}/peaks")
                grp.create_dataset("seqs", data=_onehot(rng, n, 96))
                grp.create_dataset("counts", data=rng.random(n).astype("float32"))


def test_task3_peak_classification_runs(tmp_path: Path) -> None:
    _write_task3(tmp_path)
    metrics = Task3PeakClassification(tmp_path).evaluate(_tiny_model())
    assert set(metrics) == {"accuracy", "f1"}
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0


def test_task4_chromatin_activity_runs(tmp_path: Path) -> None:
    _write_task4(tmp_path)
    metrics = Task4ChromatinActivity(tmp_path).evaluate(_tiny_model())
    # only the 2 cell types present in the fixture h5 are scored.
    assert "pearson_mean" in metrics
    assert "GM12878/pearson" in metrics
    assert "K562/pearson" in metrics


def test_supervised_tasks_missing_data_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Task3PeakClassification(tmp_path).evaluate(_tiny_model())
    with pytest.raises(FileNotFoundError):
        Task4ChromatinActivity(tmp_path).evaluate(_tiny_model())


def test_dart_eval_lists_five_tasks() -> None:
    from evaluators.dart_eval import Evaluator

    names = {t.name for t in Evaluator().tasks()}
    assert names == {
        "task1_motif_discovery",
        "task2_footprinting",
        "task3_peak_classification",
        "task4_chromatin_activity",
        "task5_variant_effect",
    }


def test_dart_eval_chromosomes_knob_threads_through() -> None:
    from evaluators.dart_eval import Evaluator

    tasks = {t.name: t for t in Evaluator(chromosomes=["chr21"]).tasks()}
    assert tasks["task1_motif_discovery"].chromosomes == frozenset({"chr21"})
    assert tasks["task5_variant_effect"].chromosomes == frozenset({"chr21"})
