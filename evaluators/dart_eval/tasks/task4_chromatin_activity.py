from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import torch
from loguru import logger
from models.base import Model

from evaluators.dart_eval.tasks.base import DartEvalTask
from evaluators.dart_eval.tasks.probe import decode_onehot, embed_sequences, subsample_indices


# Patel 2024 -- DART-Eval Task 4, chromatin-activity regression (patel2024dart).
class Task4ChromatinActivity(DartEvalTask):
    """Chromatin-activity regression (DART-Eval Task 4, supervised linear probe).

    For each of 5 cell types `data.h5` ships 2114-bp one-hot peak sequences with
    a log-scale ATAC read-count target. Each sequence is mean-pool embedded; a
    `Ridge` probe is fit on the `train` peaks and scored on `test`. Reports the
    Pearson correlation per cell type plus `pearson_mean` — DART-Eval's metric.
    This is the paper's probed tier; Task 4 has no zero-shot variant.
    """

    name: ClassVar[str] = "task4_chromatin_activity"
    repo_subdir: ClassVar[str] = "src/dnalm_bench/task_2_5_single"
    CELL_TYPES: ClassVar[tuple[str, ...]] = ("GM12878", "H1ESC", "HEPG2", "IMR90", "K562")
    SUBGROUP: ClassVar[str] = "peaks"  # h5 has peaks / nonpeaks / idr_peaks

    def __init__(
        self,
        data_dir: str | Path,
        *,
        max_samples: int | None = 2000,
        chromosomes: list[str] | None = None,
    ) -> None:
        super().__init__(data_dir, max_samples=max_samples, chromosomes=chromosomes)

    def _h5(self) -> Path:
        h5 = self.synapse / "task_4_chromatin_activity" / "data.h5"
        if not h5.exists():
            raise FileNotFoundError(
                f"DART-Eval Task 4: expected {h5}. "
                "Run `python -m evaluators.dart_eval.download` (needs SYNAPSE_AUTH_TOKEN)."
            )
        return h5

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        try:
            import h5py
            import numpy as np
            from sklearn.linear_model import Ridge
        except ImportError as e:
            raise RuntimeError("Install with: uv pip install h5py scikit-learn numpy") from e
        h5_path = self._h5()
        model.eval()
        logger.info(f"task4_chromatin_activity | h5={h5_path.name} max_samples={self.max_samples}")

        # CPU fallback: hdf5 target I/O + scikit-learn probe are text-side, allow-listed.
        out: dict[str, float] = {}
        with h5py.File(h5_path, "r") as fh:
            for cell in self.CELL_TYPES:
                if cell not in fh:
                    logger.warning(f"task4_chromatin_activity | {cell} absent from h5; skip")
                    continue
                xy: dict[str, tuple[Any, Any]] = {}
                for split in ("train", "test"):
                    grp = fh[f"{cell}/{split}/{self.SUBGROUP}"]
                    idx = subsample_indices(len(grp["seqs"]), self.max_samples)
                    seqs = [decode_onehot(row) for row in grp["seqs"][idx]]
                    feats = embed_sequences(model, seqs, f"task4/{cell}/{split}")
                    xy[split] = (feats, grp["counts"][idx].astype("float64"))
                reg = Ridge(alpha=1.0).fit(*xy["train"])
                pred = reg.predict(xy["test"][0])
                true = xy["test"][1]
                pearson = float(np.corrcoef(pred, true)[0, 1])
                out[f"{cell}/pearson"] = pearson
                logger.info(f"task4_chromatin_activity | {cell} | pearson={pearson:.4f}")
        if not out:
            raise RuntimeError("DART-Eval Task 4: no cell type produced a metric")
        out["pearson_mean"] = sum(out.values()) / len(out)
        logger.info(f"task4_chromatin_activity | pearson_mean={out['pearson_mean']:.4f}")
        return out
