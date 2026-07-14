from __future__ import annotations

import time
from pathlib import Path
from typing import Any, ClassVar

import torch
from loguru import logger
from models.base import Model

from evaluators.bend.tasks.base import BendTask
from evaluators.scoring import masked_pseudo_nll

_LOG_EVERY = 50  # variants between progress lines

_GENOME = "GRCh38.primary_assembly.genome.fa"
_BEDS = ("variant_effects_disease.bed", "variant_effects_expression.bed")
# header-name aliases the parser will accept for each canonical column
_ALIASES: dict[str, tuple[str, ...]] = {
    "chromosome": ("chromosome", "chrom", "chr"),
    "pos": ("pos", "position", "start"),
    "ref": ("ref", "reference", "allele1"),
    "alt": ("alt", "alternate", "allele2"),
    "label": ("label", "y", "effect"),
}


def _column_index(header: list[str], canonical: str) -> int:
    for name in _ALIASES[canonical]:
        if name in header:
            return header.index(name)
    raise RuntimeError(
        f"BEND variant_effect: column for `{canonical}` not in header={header}; "
        f"expected one of {_ALIASES[canonical]}"
    )


class VariantEffect(BendTask):
    """Zero-shot variant-effect scoring on the BEND `variant_effects_*.bed` files.

    For each variant we build a `window`-bp window centred on `pos`, substitute
    `ref` and `alt` at the centre, score both with `masked_pseudo_nll`, and take
    `|ΔNLL|` as the predicted effect magnitude. AUROC of that magnitude vs. the
    binary `label` is reported per file (`disease/auroc`, `expression/auroc`),
    mirroring DART-Eval Task 5's metric on a different variant set.
    """

    name: ClassVar[str] = "variant_effect"

    def __init__(
        self,
        data_dir: str | Path,
        *,
        window: int = 512,
        max_samples: int | None = None,
    ) -> None:
        # BendTask.__init__ takes different kwargs; bypass it for this zero-shot variant.
        self.data_dir = Path(data_dir)
        self.repo = self.data_dir / "repo"
        self.window = window
        self.max_samples = max_samples

    def _score_bed(
        self, bed: Path, fa: Any, model: Model, roc_auc: Any
    ) -> tuple[int, int, float] | None:
        sub = bed.stem.replace("variant_effects_", "")
        with bed.open() as fh:
            header = fh.readline().rstrip("\n").split("\t")
            ic = _column_index(header, "chromosome")
            ip = _column_index(header, "pos")
            iref = _column_index(header, "ref")
            ialt = _column_index(header, "alt")
            ilab = _column_index(header, "label")
            ext = self.window // 2
            scores: list[float] = []
            labels: list[int] = []
            t_start = time.perf_counter()
            logger.info(f"variant_effect/{sub} | start | bed={bed.name} window={self.window}")
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= max(ic, ip, iref, ialt, ilab):
                    continue
                chrom = parts[ic]
                if chrom not in fa:
                    alt_chrom = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
                    if alt_chrom in fa:
                        chrom = alt_chrom
                    else:
                        continue
                pos = int(parts[ip]) - 1  # 1-based to 0-based
                ref, alt = parts[iref].upper(), parts[ialt].upper()
                left = str(fa[chrom][max(pos - ext, 0) : pos]).upper()
                right = str(fa[chrom][pos + 1 : pos + ext]).upper()
                ref_nll = masked_pseudo_nll(model, left + ref + right)
                alt_nll = masked_pseudo_nll(model, left + alt + right)
                scores.append(abs(ref_nll - alt_nll))
                labels.append(int(parts[ilab]))
                if len(scores) % _LOG_EVERY == 0:
                    elapsed = time.perf_counter() - t_start
                    rate = len(scores) / elapsed if elapsed else 0.0
                    logger.info(
                        f"variant_effect/{sub} | scored {len(scores)} "
                        f"elapsed={elapsed:.1f}s rate={rate:.1f}/s"
                    )
                if self.max_samples is not None and len(scores) >= self.max_samples:
                    break
        if len(set(labels)) < 2 or not scores:
            return None
        return len(scores), len(set(labels)), float(roc_auc(labels, scores))

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        try:
            import pyfaidx
            from sklearn.metrics import roc_auc_score
        except ImportError as e:
            raise RuntimeError("Install with: uv pip install pyfaidx scikit-learn") from e
        genome = self.data_dir / "data" / "genomes" / _GENOME
        # BEND ships these under `data/variant_effects/` (plural); the task name stays
        # singular so the metric key prefix matches the BEND paper.
        beds = [self.data_dir / "data" / "variant_effects" / b for b in _BEDS]
        missing = [str(p) for p in [genome, *beds] if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "BEND variant_effect: missing inputs " + ", ".join(missing) + "; "
                "run `python -m evaluators.bend.download`."
            )
        model.eval()
        fa = pyfaidx.Fasta(str(genome))
        out: dict[str, float] = {}
        for bed in beds:
            result = self._score_bed(bed, fa, model, roc_auc_score)
            if result is None:
                logger.warning(f"variant_effect: skipping {bed.name} — no usable variants/labels")
                continue
            n, n_classes, auroc = result
            sub = bed.stem.replace("variant_effects_", "")
            logger.info(f"variant_effect/{sub} | n={n} classes={n_classes} | auroc={auroc:.4f}")
            out[f"{sub}/auroc"] = auroc
        fa.close()
        if not out:
            raise RuntimeError("BEND variant_effect: no .bed produced a metric")
        return out
