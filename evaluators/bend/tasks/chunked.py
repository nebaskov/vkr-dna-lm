"""Chunked per-position BEND tasks — gene_finding and enhancer_annotation.

# Marin 2024 -- BEND benchmark (marin2024bend). BEND scores its per-nucleotide
# task (gene_finding, 9-class) and its per-128bp-bin task (enhancer_annotation,
# binary) with a downstream CNN over the model's per-position embedding track.
# The recursive model's adaptive tokenizer merges nucleotides, so a faithful
# per-nucleotide track is unavailable; instead each labelled region is split
# into fixed `CHUNK`-bp windows, every window is embedded + mean-pooled
# independently, and a linear probe is fit over the resulting chunk features
# (window-majority label where the labels are per-nucleotide). This is a
# chunked approximation of BEND's per-position protocol — see the README note.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, ClassVar

import torch
from loguru import logger
from models.base import Model

from evaluators.bend.tasks.base import BendTask

_LOG_EVERY = 2000  # chunks between progress lines while embedding


class ChunkedBendTask(BendTask):
    """Linear probe over fixed-size chunks of long BEND regions.

    Subclasses set the file ClassVars plus `CHUNK` / `N_CLASSES` / `METRIC`,
    `LABELS_BINNED`, and `TEST_SPLITS` (the `split`-column values routed to the
    test set). Per-region labels come from the task's `.hdf5` (`labels` dataset,
    one variable-length array per `.bed` row); `LABELS_BINNED` selects direct
    per-128bp-bin indexing vs. per-nucleotide chunk-majority voting.
    """

    BED_FILE: ClassVar[str]
    HDF5_FILE: ClassVar[str]
    GENOME_FILE: ClassVar[str] = "GRCh38.primary_assembly.genome.fa"
    CHUNK: ClassVar[int] = 128
    N_CLASSES: ClassVar[int] = 2
    METRIC: ClassVar[str] = "auprc"  # "mcc" | "auprc"
    LABELS_BINNED: ClassVar[bool] = False
    TEST_SPLITS: ClassVar[frozenset[str]] = frozenset({"test"})

    def __init__(self, data_dir: str | Path, *, max_samples: int | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.repo = self.data_dir / "repo"
        self.max_samples = max_samples

    def _resolve_paths(self) -> tuple[Path, Path, Path]:
        task_dir = self.data_dir / "data" / self.name
        bed = task_dir / type(self).BED_FILE
        hdf5 = task_dir / type(self).HDF5_FILE
        genome = self.data_dir / "data" / "genomes" / type(self).GENOME_FILE
        missing = [str(p) for p in (bed, hdf5, genome) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"{self.name}: missing {', '.join(missing)}; "
                "run `python -m evaluators.bend.download`."
            )
        return bed, hdf5, genome

    def _read_bed(self, bed: Path) -> list[tuple[str, int, int, str]]:
        """Parse `(chromosome, start, end, split)` per region from the `.bed` header."""
        rows: list[tuple[str, int, int, str]] = []
        with bed.open() as fh:
            header = fh.readline().rstrip("\n").split("\t")
            ic, istart, iend = (header.index(c) for c in ("chromosome", "start", "end"))
            isplit = header.index("split")
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= max(ic, istart, iend, isplit):
                    continue
                rows.append((parts[ic], int(parts[istart]), int(parts[iend]), parts[isplit]))
        return rows

    def _chunk_label(self, label_array: Any, c: int) -> int:
        """Label for chunk `c`: direct bin index, or per-nucleotide majority vote."""
        import numpy as np

        if type(self).LABELS_BINNED:
            return int(label_array[c])
        chunk = label_array[c * self.CHUNK : (c + 1) * self.CHUNK]
        vals, counts = np.unique(chunk, return_counts=True)
        return int(vals[int(counts.argmax())])

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        try:
            import h5py
            import numpy as np
            import pyfaidx
            from sklearn.linear_model import LogisticRegression
        except ImportError as e:
            raise RuntimeError(
                "Install with: uv pip install h5py pyfaidx scikit-learn numpy"
            ) from e
        bed, hdf5, genome_path = self._resolve_paths()
        model.eval()
        logger.info(
            f"{self.name} | bed={bed.name} hdf5={hdf5.name} genome={genome_path.name} "
            f"chunk={self.CHUNK} metric={self.METRIC} max_samples={self.max_samples}"
        )
        # CPU fallback: hdf5 label I/O + scikit-learn probe are text-side, allow-listed.
        with h5py.File(hdf5, "r") as fh:
            labels_ds = fh["labels"]
            label_arrays = [np.asarray(labels_ds[i]) for i in range(len(labels_ds))]
        rows = self._read_bed(bed)
        if len(rows) != len(label_arrays):
            raise RuntimeError(
                f"{self.name}: {len(rows)} bed rows vs {len(label_arrays)} label arrays"
            )

        fa = pyfaidx.Fasta(str(genome_path))
        feats: dict[str, list[Any]] = {"train": [], "test": []}
        labs: dict[str, list[int]] = {"train": [], "test": []}
        # `max_samples` caps regions per split, not chunks: a region spans 100 kb /
        # a whole transcript so its chunks carry diverse labels — capping chunks
        # sequentially would collapse a tiny run to one class (positives cluster).
        cap = self.max_samples
        seen: dict[str, int] = {"train": 0, "test": 0}
        t0 = time.perf_counter()
        n_embed = 0
        for (chrom, start, end, split), label_array in zip(rows, label_arrays, strict=True):
            if chrom not in fa:
                continue
            key = "test" if split in type(self).TEST_SPLITS else "train"
            if cap is not None and seen[key] >= cap:
                if seen["train"] >= cap and seen["test"] >= cap:
                    break
                continue
            seen[key] += 1
            for c in range((end - start) // self.CHUNK):
                lo = start + c * self.CHUNK
                seq = str(fa[chrom][lo : lo + self.CHUNK]).upper()
                if len(seq) < self.CHUNK:
                    break
                feats[key].append(model.embed_tokens(seq).mean(dim=0).cpu().numpy())
                labs[key].append(self._chunk_label(label_array, c))
                n_embed += 1
                if n_embed % _LOG_EVERY == 0:
                    elapsed = time.perf_counter() - t0
                    logger.info(
                        f"{self.name} | embedded {n_embed} chunks from "
                        f"{seen['train']}+{seen['test']} regions "
                        f"elapsed={elapsed:.1f}s rate={n_embed / elapsed:.1f}/s"
                    )
        fa.close()
        if not feats["train"] or not feats["test"]:
            raise RuntimeError(
                f"{self.name}: empty split — train={len(feats['train'])} "
                f"test={len(feats['test'])} (check TEST_SPLITS={set(type(self).TEST_SPLITS)})"
            )

        x_tr, y_tr = np.stack(feats["train"]), np.array(labs["train"], dtype=np.int64)
        x_te, y_te = np.stack(feats["test"]), np.array(labs["test"], dtype=np.int64)
        if len(np.unique(y_tr)) < 2:
            raise RuntimeError(f"{self.name}: train chunks collapsed to one class")
        logger.info(f"{self.name} | fitting probe on train={x_tr.shape} test={x_te.shape}")
        clf = LogisticRegression(max_iter=1000).fit(x_tr, y_tr)
        return self._score(clf, x_te, y_te)

    def _score(self, clf: Any, x_te: Any, y_te: Any) -> dict[str, float]:
        metric = type(self).METRIC
        if metric == "mcc":
            from sklearn.metrics import matthews_corrcoef

            mcc = float(matthews_corrcoef(y_te, clf.predict(x_te)))
            logger.info(f"{self.name} | n_test={len(y_te)} | mcc={mcc:.4f}")
            return {"mcc": mcc}
        if metric == "auprc":
            from sklearn.metrics import average_precision_score

            classes = list(clf.classes_)
            if 1 not in classes:
                raise RuntimeError(f"{self.name}: positive class absent from train split")
            proba = clf.predict_proba(x_te)[:, classes.index(1)]
            auprc = float(average_precision_score(y_te, proba))
            logger.info(f"{self.name} | n_test={len(y_te)} | auprc={auprc:.4f}")
            return {"auprc": auprc}
        raise ValueError(f"{self.name}: unknown METRIC {metric!r} (expected 'mcc' or 'auprc')")
