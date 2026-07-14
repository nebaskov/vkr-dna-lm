from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import ClassVar

import torch
import torch.nn.functional as F
from loguru import logger
from models.base import Model

from evaluators.dart_eval.tasks.base import DartEvalTask

_CHUNK = 256  # cCRE pairs per forward-pass batch

_CCRE_BED = "ENCFF420VPZ.bed"
_CCRE_TSV = "ENCFF420VPZ_processed.tsv"
_GENOME = "GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta"

# Official DART-Eval test-chromosome split — identical across all baseline
# evaluation scripts in kundajelab/DART-Eval (patel2024dart).
_TEST_CHROMS: frozenset[str] = frozenset(
    ["chr5", "chr10", "chr14", "chr18", "chr20", "chr22"]
)


class Task1MotifDiscovery(DartEvalTask):
    """Paired-control regulatory-element prioritization (DART-Eval Task 1, zero-shot).

    Delegates entirely to the original DART-Eval pipeline (patel2024dart):
      - PairedControlDataset for data loading (350 bp windows, deterministic
        per-cCRE dinucleotide shuffle, reverse-complement augmentation)
      - MaskedZeroShotScore.score() for position-major masked pseudo-log-
        likelihood scoring (one forward pass per position across a batch)
      - 6 official test chromosomes: chr5, chr10, chr14, chr18, chr20, chr22

    Requires `task_1_ccre/processed_inputs/ENCFF420VPZ_processed.tsv` from
    Synapse (downloaded by `evaluator.download()`).
    """

    name: ClassVar[str] = "task1_motif_discovery"
    repo_subdir: ClassVar[str] = "src/dnalm_bench/task_1_paired_control"

    def __init__(
        self,
        data_dir: str | Path,
        *,
        max_samples: int | None = None,
        chromosomes: list[str] | None = None,
        seed: int = 0,
    ) -> None:
        # Default to the paper's test-chromosome split when no override is given.
        effective_chroms = chromosomes if chromosomes is not None else list(_TEST_CHROMS)
        super().__init__(data_dir, max_samples=max_samples, chromosomes=effective_chroms)
        self.seed = seed

    def _paths(self) -> tuple[Path, Path, Path]:
        tsv = self.synapse / "task_1_ccre" / "processed_inputs" / _CCRE_TSV
        bed = self.synapse / "task_1_ccre" / "input_data" / _CCRE_BED
        genome = self.synapse / "refs" / _GENOME
        if not tsv.exists():
            raise FileNotFoundError(
                f"DART-Eval Task 1: processed TSV not found at {tsv}. "
                "Re-run `python -m evaluators.dart_eval.download` to fetch "
                "processed_inputs/ from Synapse (needs SYNAPSE_AUTH_TOKEN)."
            )
        if not genome.exists():
            raise FileNotFoundError(
                f"DART-Eval Task 1: genome not found at {genome}. "
                "Run `python -m evaluators.dart_eval.download` (needs SYNAPSE_AUTH_TOKEN)."
            )
        return tsv, bed, genome

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        # Add cloned repo to path so we can import their classes.
        repo_src = str(self.repo / "src")
        if repo_src not in sys.path:
            sys.path.insert(0, repo_src)

        from dnalm_bench.task_1_paired_control.components import (  # type: ignore[import]
            PairedControlDataset,
        )
        from dnalm_bench.task_1_paired_control.zero_shot.evaluators import (  # type: ignore[import]
            MaskedZeroShotScore,
            ZeroShotPairedControlEvaluator,
        )
        from dnalm_bench.utils import onehot_to_chars  # type: ignore[import]
        from torch.utils.data import DataLoader, Subset

        tsv, _bed, genome = self._paths()
        _model = model

        class _OurEvaluator(ZeroShotPairedControlEvaluator, MaskedZeroShotScore):
            def __init__(self, dataset: PairedControlDataset, batch_size: int, device: torch.device) -> None:
                self._model = _model
                super().__init__(dataset, batch_size, num_workers=0, device=device)

            @property
            def mask_token(self) -> int:  # type: ignore[override]
                return int(self._model.tokenizer.mask_token_id)

            def tokenize(self, seqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
                # seqs: (B, T, 4) int8 one-hot from DataLoader
                strings = onehot_to_chars(seqs.numpy())  # list[str] length B
                tok = self._model.tokenizer
                ids = torch.stack([tok.encode(s) for s in strings]).to(self.device)  # (B, T)
                T = ids.shape[1]
                # No BOS/EOS in our char tokenizer — score the full window.
                starts = torch.zeros(len(strings), device=self.device)
                ends = torch.full((len(strings),), float(T), device=self.device)
                return ids, starts, ends, None  # attention_mask unused

            def model_fwd(
                self,
                tokens_in: torch.Tensor,
                attention_mask: torch.Tensor | None,
                tokens_unmasked: torch.Tensor,
            ) -> torch.Tensor:
                logits, _, _ = self._model(tokens_in)            # (B, T, vocab)
                lp = F.log_softmax(logits.float(), dim=-1)       # (B, T, vocab)
                # Extract log-prob of the true token at each position.
                return lp.gather(-1, tokens_unmasked.unsqueeze(-1)).squeeze(-1)  # (B, T)

        dataset = PairedControlDataset(
            genome_fa=str(genome),
            elements_tsv=str(tsv),
            chroms=list(self.chromosomes) if self.chromosomes else None,
            seed=self.seed,
        )

        if self.max_samples is not None:
            from torch.utils.data import Subset as _Subset
            dataset = _Subset(dataset, list(range(min(self.max_samples, len(dataset)))))

        model.eval()
        evaluator = _OurEvaluator(dataset, _CHUNK, model.device)

        logger.info(
            f"task1_motif_discovery | n_ccres={len(dataset)} "
            f"chroms={sorted(self.chromosomes) if self.chromosomes else 'all'} "
            f"batch={_CHUNK}"
        )

        # Delegate the full evaluation loop to the original DART-Eval code.
        # Writes scores.tsv + metrics.json to a temp dir we discard afterwards.
        with tempfile.TemporaryDirectory() as tmp:
            metrics = evaluator.evaluate(tmp, progress_bar=False)

        acc = float(metrics["acc"])
        mean_diff = float(metrics["mean_diff"])
        logger.info(
            f"task1_motif_discovery | acc={acc:.4f} mean_logratio={mean_diff:.4f}"
        )
        return {"accuracy": acc, "mean_logratio": mean_diff}
