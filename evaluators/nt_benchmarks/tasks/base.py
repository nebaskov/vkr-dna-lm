from __future__ import annotations

import random
from pathlib import Path
from typing import ClassVar

import torch
from loguru import logger
from models.base import Model

from evaluators.base import Task
from evaluators.scoring import zero_shot_likelihood_metrics


# Dalla-Torre 2024 -- Nucleotide Transformer downstream tasks (dallatorre2024nucleotide).
class NTTask(Task):
    """HF-hosted classification task; scored zero-shot via MLM likelihood."""

    config: ClassVar[str]

    def __init__(
        self,
        data_dir: str | Path,
        max_seq_length: int = 600,
        revised: bool = True,
        scoring: str = "single",
        max_samples: int | None = None,
        seed: int = 0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.max_seq_length = max_seq_length
        self.revised = revised
        self.scoring = scoring
        self.max_samples = max_samples
        self.seed = seed
        self._records: list[tuple[str, int]] | None = None
        self._n_classes: int = 2

    def _load_split(self, split: str) -> list[tuple[str, int]]:
        """Load `split` ∈ {train, test, validation}; filter to this task's `config`."""
        # CPU fallback: HF datasets I/O is text-side; allow-listed.
        from datasets import load_dataset

        dataset_id = (
            "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised"
            if self.revised
            else "InstaDeepAI/nucleotide_transformer_downstream_tasks"
        )
        ds = load_dataset(dataset_id, cache_dir=str(self.data_dir / "hf"))
        if split not in ds:
            raise KeyError(f"split {split!r} not in {dataset_id}; have {list(ds)}")
        rows = ds[split]
        records = [
            (row["sequence"], int(row["label"])) for row in rows if row.get("task") == self.config
        ]
        if not records:
            raise RuntimeError(
                f"no rows for task={self.config!r} split={split!r} in {dataset_id}; "
                f"available tasks: {sorted({r['task'] for r in rows})[:8]}..."
            )
        return records

    def _load(self) -> list[tuple[str, int]]:
        if self._records is not None:
            return self._records
        try:
            records = self._load_split("test")
        except KeyError:
            records = self._load_split("validation")
        self._n_classes = max((y for _, y in records), default=1) + 1
        self._records = records
        return records

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        model.eval()
        records = self._load()
        if self.max_samples is not None and len(records) > self.max_samples:
            records = random.Random(self.seed).sample(records, self.max_samples)
        seqs = [s[: self.max_seq_length] for s, _ in records]
        labels = torch.tensor([y for _, y in records], dtype=torch.long, device=model.device)
        logger.info(
            f"{self.name} | scoring={self.scoring} n={len(records)} classes={self._n_classes}"
        )
        metrics = zero_shot_likelihood_metrics(
            model, seqs, labels, n_classes=self._n_classes, scoring=self.scoring
        )
        logger.info(f"{self.name} | n={len(records)} | classes={self._n_classes} | {metrics}")
        return metrics
