from __future__ import annotations

import time
from pathlib import Path
from typing import Any, ClassVar

import torch
from loguru import logger
from models.base import Model

from evaluators.base import Task

_EMBED_LOG_EVERY = 100  # regions between progress lines while embedding


def _multi_hot(indices: list[int], depth: int) -> list[int]:
    vec = [0] * depth
    for i in indices:
        if 0 <= i < depth:
            vec[i] = 1
    return vec


# Marin 2024 -- BEND benchmark (marin2024bend). The region-level supervised tasks
# (chromatin_accessibility / histone_modification / cpg_methylation) are 512-bp
# inputs → one multi-label output bin (`output_downsample_window == input length`),
# so a linear probe on mean-pooled token embeddings realizes BEND's downstream-CNN
# protocol; the `.bed` `label` column is a comma-separated list of indices, multi-hot
# encoded against `LABELS` (matching `bend.io.sequtils`).
class BendTask(Task):
    """Linear-probe BEND task over region-level multi-label `.bed` data.

    Subclasses for the 512-bp tasks set `BED_FILE`, `GENOME_FILE`, and `LABELS`;
    the per-nucleotide tasks (gene_finding, enhancer_annotation) and ones whose
    data isn't on the ERDA share (splice_site) leave `BED_FILE` unset and stay
    scaffolds.
    """

    BED_FILE: ClassVar[str | None] = None
    GENOME_FILE: ClassVar[str] = "GRCh38.primary_assembly.genome.fa"
    LABELS: ClassVar[int] = 1

    def __init__(
        self,
        data_dir: str | Path,
        *,
        n_labels: int | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.repo = self.data_dir / "repo"
        self.n_labels = n_labels if n_labels is not None else type(self).LABELS
        self.max_samples = max_samples

    def _paths(self) -> tuple[Path, Path]:
        bed_file = type(self).BED_FILE
        if bed_file is None:
            raise NotImplementedError(
                f"{self.name}: BEND linear-probe scoring not wired (per-nucleotide task or "
                f"no data on the ERDA share); see {self.repo}/bend/ for the upstream protocol."
            )
        bed = self.data_dir / "data" / self.name / bed_file
        genome = self.data_dir / "data" / "genomes" / type(self).GENOME_FILE
        if not bed.exists() or not genome.exists():
            raise FileNotFoundError(
                f"{self.name}: expected {bed} and {genome}; "
                "run `python -m evaluators.bend.download`."
            )
        return bed, genome

    def _load_split(self, bed: Path, fa: Any) -> dict[str, list[tuple[str, list[int]]]]:
        """Read the region `.bed` → `{split: [(sequence, multi_hot_label), ...]}`."""
        out: dict[str, list[tuple[str, list[int]]]] = {"train": [], "test": []}
        with bed.open() as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                try:
                    start, end = int(parts[1]), int(parts[2])
                except ValueError:
                    continue  # header row
                split = "test" if parts[-1].lower().startswith("test") else "train"  # valid→train
                chrom = parts[0]
                if chrom not in fa:
                    # BEND BED files mix `chr1` and bare `1` chrom naming across tasks;
                    # toggle the prefix so a single FASTA works for both.
                    alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
                    if alt in fa:
                        chrom = alt
                    else:
                        continue
                if self.max_samples is not None and len(out[split]) >= self.max_samples:
                    continue
                seq = str(fa[chrom][start:end]).upper()
                if not seq:
                    continue
                idx = [int(x) for x in parts[-2].split(",") if x.strip().lstrip("-").isdigit()]
                out[split].append((seq, _multi_hot(idx, self.n_labels)))
        return out

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        try:
            import numpy as np
            import pyfaidx
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import roc_auc_score
            from sklearn.multioutput import MultiOutputClassifier
        except ImportError as e:
            raise RuntimeError("Install with: uv pip install pyfaidx scikit-learn numpy") from e
        bed, genome_path = self._paths()
        model.eval()
        logger.info(
            f"{self.name} | bed={bed.name} genome={genome_path.name} "
            f"n_labels={self.n_labels} max_samples={self.max_samples}"
        )
        fa = pyfaidx.Fasta(str(genome_path))
        split = self._load_split(bed, fa)
        fa.close()
        logger.info(
            f"{self.name} | loaded train={len(split['train'])} test={len(split['test'])} regions"
        )
        if not split["train"] or not split["test"]:
            raise RuntimeError(f"{self.name}: empty train/test split in {bed}")

        def embed(rows: list[tuple[str, list[int]]], tag: str) -> tuple[Any, Any]:
            # CPU fallback: hand the pooled embeddings to scikit-learn (allow-listed).
            t0 = time.perf_counter()
            feats: list[Any] = []
            for i, (seq, _) in enumerate(rows, 1):
                feats.append(model.embed_tokens(seq).mean(dim=0).cpu().numpy())
                if i % _EMBED_LOG_EVERY == 0:
                    elapsed = time.perf_counter() - t0
                    logger.info(
                        f"{self.name} | embed {tag} {i}/{len(rows)} "
                        f"elapsed={elapsed:.1f}s rate={i / elapsed:.1f}/s"
                    )
            x = np.stack(feats)
            y = np.array([lab for _, lab in rows], dtype=np.int64)
            return x, y

        x_tr, y_tr = embed(split["train"], "train")
        x_te, y_te = embed(split["test"], "test")
        logger.info(f"{self.name} | fitting MultiOutputClassifier on {x_tr.shape}")
        keep = [j for j in range(self.n_labels) if len(np.unique(y_tr[:, j])) > 1]
        if not keep:
            raise RuntimeError(f"{self.name}: no label varies in the train split")
        clf = MultiOutputClassifier(LogisticRegression(max_iter=1000)).fit(x_tr, y_tr[:, keep])
        proba = clf.predict_proba(x_te)  # len == len(keep); each (n_te, n_classes)
        scores = np.column_stack(
            [p[:, 1] if p.shape[1] == 2 else np.zeros(p.shape[0]) for p in proba]
        )
        aucs = [
            float(roc_auc_score(y_te[:, keep[k]], scores[:, k]))
            for k in range(len(keep))
            if len(np.unique(y_te[:, keep[k]])) > 1
        ]
        if not aucs:
            raise RuntimeError(f"{self.name}: no scored label varies in the test split")
        auroc = float(np.mean(aucs))
        logger.info(
            f"{self.name} | train={len(split['train'])} test={len(split['test'])} "
            f"labels_scored={len(aucs)}/{self.n_labels} | auroc_macro={auroc:.4f}"
        )
        return {"auroc_macro": auroc}
