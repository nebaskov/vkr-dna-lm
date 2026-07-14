from __future__ import annotations

import random
from pathlib import Path
from typing import ClassVar

import torch
from loguru import logger
from models.base import Model

from evaluators.base import Task
from evaluators.scoring import zero_shot_likelihood_metrics


# Grešová 2023 -- Genomic Benchmarks (gresova2023genomic).
class GenomicBenchmarksTask(Task):
    """Per-class folder of .txt sequences; binary classification.

    Scored zero-shot via per-token MLM likelihood (patel2024dart pattern):
    the class with lower negative-log-likelihood under the model wins.
    """

    dataset: ClassVar[str]
    n_classes: ClassVar[int] = 2

    def __init__(
        self,
        data_dir: str | Path,
        max_seq_length: int = 512,
        scoring: str = "single",
        max_samples: int | None = None,
        seed: int = 0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.max_seq_length = max_seq_length
        self.scoring = scoring
        self.max_samples = max_samples
        self.seed = seed

    def _load_split(self, split: str) -> list[tuple[str, int]]:
        root = self.data_dir / self.dataset / split
        if not root.exists():
            raise FileNotFoundError(root)
        # Label = index of the class folder in sorted order, matching the
        # genomic_benchmarks package convention (negative<positive for binary;
        # enhancer<ocr<promoter for human_ensembl_regulatory).
        label_dirs = sorted(d for d in root.iterdir() if d.is_dir())
        records: list[tuple[str, int]] = []
        for label, label_dir in enumerate(label_dirs):
            for fa in label_dir.glob("*.txt"):
                records.append((fa.read_text().strip(), label))
        return records

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        model.eval()
        records = self._load_split("test")
        if self.max_samples is not None and len(records) > self.max_samples:
            records = random.Random(self.seed).sample(records, self.max_samples)
        seqs = [seq[: self.max_seq_length] for seq, _ in records]
        labels = torch.tensor([y for _, y in records], dtype=torch.long, device=model.device)
        logger.info(f"{self.name} | scoring={self.scoring} n={len(records)}")
        metrics = zero_shot_likelihood_metrics(
            model, seqs, labels, n_classes=self.n_classes, scoring=self.scoring
        )
        logger.info(f"{self.name} | n={len(records)} | {metrics}")
        return metrics
