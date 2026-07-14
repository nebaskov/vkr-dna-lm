from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, ClassVar

import torch
from loguru import logger
from models.base import Model

from evaluators.dart_eval.tasks.base import DartEvalTask
from evaluators.scoring import masked_pseudo_nll

_MEME = "H12CORE_meme_format.meme"
_GENOME = "GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta"
_BASES = "ACGT"


def _consensus(rows: list[list[float]]) -> str:
    return "".join(_BASES[r.index(max(r))] for r in rows)


# Patel 2024 -- DART-Eval Task 2 TF-motif footprinting (patel2024dart). Reads a
# MEME PWM file and uses each motif's consensus, matching `dnalm_bench`'s
# `read_meme` / `motif_footprinting_dataset` / `footprint_eval_likelihoods`.
def read_meme_consensus(path: Path) -> dict[str, str]:
    """Parse a MEME v4 PWM file → `{motif_name: consensus_sequence}` (per-position argmax)."""
    motifs: dict[str, str] = {}
    name: str | None = None
    width: int | None = None
    rows: list[list[float]] = []
    with path.open() as fh:
        for line in fh:
            if name is None:
                if line.startswith("MOTIF"):
                    name = line.split()[1]
                continue
            if width is None:
                if line.startswith("letter-probability matrix"):
                    width = int(line.split("w=")[1].split()[0])
                    rows = []
                continue
            if len(rows) < width:
                rows.append([float(x) for x in line.split()])
                continue
            motifs[name] = _consensus(rows)
            name, width = None, None
    if name is not None and width is not None and len(rows) == width:
        motifs[name] = _consensus(rows)
    return motifs


def _insert_motif(seq: str, motif: str) -> str:
    """Replace the middle `len(motif)` bp of `seq` with `motif`."""
    i = len(seq) // 2 - len(motif) // 2
    return seq[:i] + motif + seq[i + len(motif) :]


def _scramble(motif: str, rng: random.Random) -> str:
    chars = list(motif)
    if len(set(chars)) > 1:
        original = chars[:]
        while chars == original:
            rng.shuffle(chars)
    return "".join(chars)


class Task2Footprinting(DartEvalTask):
    """TF-motif footprinting (DART-Eval Task 2, zero-shot likelihood).

    Each HOCOMOCO v12 motif's consensus is inserted into the centre of random
    genomic background windows; a control inserts a scrambled consensus instead.
    A model that recognizes TF motifs should give the real-motif insert a lower
    per-token NLL than the scrambled one — `footprint_accuracy` is the mean over
    motifs of the fraction of backgrounds where it does (the upstream per-motif
    accuracy, macro-averaged), `mean_logratio` the mean `NLL(scrambled) - NLL(real)`.
    Uses whole-window NLL, not the upstream masked per-position score.
    """

    name: ClassVar[str] = "task2_footprinting"
    repo_subdir: ClassVar[str] = "src/dnalm_bench/task_2_5_single"

    def __init__(
        self,
        data_dir: str | Path,
        *,
        n_backgrounds: int = 100,
        max_samples: int | None = 50,
        window: int = 350,
        chromosomes: list[str] | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(data_dir, max_samples=max_samples, chromosomes=chromosomes)
        self.n_backgrounds = n_backgrounds
        self.window = window
        self.seed = seed

    def _paths(self) -> tuple[Path, Path]:
        meme = self.synapse / "task_2_footprinting" / "input_data" / _MEME
        genome = self.synapse / "refs" / _GENOME
        if not meme.exists() or not genome.exists():
            raise FileNotFoundError(
                f"DART-Eval Task 2: expected {meme} and {genome}. "
                "Run `python -m evaluators.dart_eval.download` (needs SYNAPSE_AUTH_TOKEN)."
            )
        return meme, genome

    def _sample_backgrounds(self, fa: Any, rng: random.Random) -> list[str]:
        names = [rec.name for rec in fa if len(rec) > self.window]
        if self.chromosomes is not None:
            names = [n for n in names if n in self.chromosomes]
        if not names:
            raise RuntimeError("DART-Eval Task 2: no contig long enough for background windows")
        out: list[str] = []
        for _ in range(self.n_backgrounds * 20):
            if len(out) >= self.n_backgrounds:
                break
            chrom = rng.choice(names)
            start = rng.randrange(0, len(fa[chrom]) - self.window)
            seq = str(fa[chrom][start : start + self.window]).upper()
            if len(seq) == self.window and seq.count("N") <= self.window // 10:
                out.append(seq)
        return out

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        try:
            import pyfaidx
        except ImportError as e:
            raise RuntimeError("Install with: uv pip install pyfaidx") from e
        meme, genome_path = self._paths()
        motifs = read_meme_consensus(meme)
        if not motifs:
            raise RuntimeError(f"DART-Eval Task 2: no motifs parsed from {meme}")
        if self.max_samples is not None:
            motifs = dict(list(motifs.items())[: self.max_samples])
        model.eval()
        rng = random.Random(self.seed)
        fa = pyfaidx.Fasta(str(genome_path))
        backgrounds = self._sample_backgrounds(fa, rng)
        fa.close()
        if not backgrounds:
            raise RuntimeError("DART-Eval Task 2: sampled no usable background windows")
        logger.info(
            f"task2_footprinting | motifs={len(motifs)} backgrounds={len(backgrounds)} "
            f"window={self.window} meme={meme.name}"
        )
        per_motif_acc: list[float] = []
        per_motif_diff: list[float] = []
        t_start = time.perf_counter()
        for i, (mname, motif_seq) in enumerate(motifs.items(), 1):
            if len(motif_seq) >= self.window:
                continue
            scrambled = _scramble(motif_seq, rng)
            diffs: list[float] = []
            for bg in backgrounds:
                nll_true = masked_pseudo_nll(model, _insert_motif(bg, motif_seq))
                nll_shuf = masked_pseudo_nll(model, _insert_motif(bg, scrambled))
                diffs.append(nll_shuf - nll_true)
            acc_m = sum(d >= 0 for d in diffs) / len(diffs)
            per_motif_acc.append(acc_m)
            per_motif_diff.append(sum(diffs) / len(diffs))
            elapsed = time.perf_counter() - t_start
            logger.info(
                f"task2_footprinting | motif {i}/{len(motifs)} {mname} "
                f"len={len(motif_seq)} acc={acc_m:.4f} elapsed={elapsed:.1f}s"
            )
        if not per_motif_acc:
            raise RuntimeError("DART-Eval Task 2: no motif shorter than the window")
        acc = sum(per_motif_acc) / len(per_motif_acc)
        mean_diff = sum(per_motif_diff) / len(per_motif_diff)
        logger.info(
            f"task2_footprinting | motifs={len(per_motif_acc)} bg={len(backgrounds)} "
            f"| footprint_acc={acc:.4f} mean_logratio={mean_diff:.4f}"
        )
        return {"footprint_accuracy": acc, "mean_logratio": mean_diff}
