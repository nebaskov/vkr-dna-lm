from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import torch
from loguru import logger
from models.base import Model

from evaluators.dart_eval.tasks.base import DartEvalTask
from evaluators.dart_eval.tasks.probe import decode_onehot, embed_sequences, subsample_indices


# Patel 2024 -- DART-Eval Task 3, cell-type-specific peak classification (patel2024dart).
class Task3PeakClassification(DartEvalTask):
    """Cell-type peak classification (DART-Eval Task 3, supervised linear probe).

    `data.h5` ships 500-bp one-hot peak sequences with a 5-way cell-type label
    (`GM12878 / H1ESC / HEPG2 / IMR90 / K562`). Each sequence is mean-pool
    embedded; a `LogisticRegression` probe is fit on the `train` split and scored
    on `test`. Reports `accuracy` (DART-Eval's metric) and macro `f1`. This is
    the paper's probed tier — Task 3 has no zero-shot variant.
    """

    name: ClassVar[str] = "task3_peak_classification"
    repo_subdir: ClassVar[str] = "src/dnalm_bench/task_2_5_single"

    def __init__(
        self,
        data_dir: str | Path,
        *,
        max_samples: int | None = 2000,
        chromosomes: list[str] | None = None,
    ) -> None:
        super().__init__(data_dir, max_samples=max_samples, chromosomes=chromosomes)

    def _h5(self) -> Path:
        h5 = self.synapse / "task_3_peak_classification" / "data.h5"
        if not h5.exists():
            raise FileNotFoundError(
                f"DART-Eval Task 3: expected {h5}. "
                "Run `python -m evaluators.dart_eval.download` (needs SYNAPSE_AUTH_TOKEN)."
            )
        return h5

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        try:
            import h5py
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import f1_score
        except ImportError as e:
            raise RuntimeError("Install with: uv pip install h5py scikit-learn numpy") from e
        h5_path = self._h5()
        model.eval()
        logger.info(f"task3_peak_classification | h5={h5_path.name} max_samples={self.max_samples}")

        # CPU fallback: hdf5 label I/O + scikit-learn probe are text-side, allow-listed.
        feats: dict[str, Any] = {}
        labels: dict[str, Any] = {}
        with h5py.File(h5_path, "r") as fh:
            for split in ("train", "test"):
                seqs_ds, labels_ds = fh[f"{split}/seqs"], fh[f"{split}/labels"]
                idx = subsample_indices(len(seqs_ds), self.max_samples)
                seqs = [decode_onehot(row) for row in seqs_ds[idx]]
                feats[split] = embed_sequences(model, seqs, f"task3_peak_classification/{split}")
                labels[split] = labels_ds[idx].astype("int64")

        logger.info(f"task3_peak_classification | fitting probe on {feats['train'].shape}")
        clf = LogisticRegression(max_iter=1000).fit(feats["train"], labels["train"])
        pred = clf.predict(feats["test"])
        acc = float((pred == labels["test"]).mean())
        f1 = float(f1_score(labels["test"], pred, average="macro"))
        logger.info(f"task3_peak_classification | accuracy={acc:.4f} f1={f1:.4f}")
        return {"accuracy": acc, "f1": f1}
