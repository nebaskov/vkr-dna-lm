from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch
from loguru import logger
from models.base import Model

from evaluators.dart_eval.tasks.base import DartEvalTask
from evaluators.scoring import masked_pseudo_nll

_LOG_EVERY = 100  # variants between progress lines


@dataclass(frozen=True)
class _Subset:
    """One of the two QTL benchmarks bundled in DART-Eval Task 5 (column names differ)."""

    name: str
    tsv: str
    genome: str
    chrom_col: str
    pos_col: str
    ref_col: str
    alt_col: str
    label_col: str
    sig_labels: tuple[int, ...]
    ctrl_labels: tuple[int, ...]
    filter_cols: tuple[str, ...]  # rows kept only where every one of these is truthy


# Patel 2024 -- DART-Eval Task 5 zero-shot variant-effect prediction (patel2024dart).
# Afr.CaQTLS / yoruban.dsqtls TSV schemas and the IsUsed/in_peaks/var.isused filters
# match the upstream `dnalm_bench.task_5_variant_effect_prediction.variant_tasks` code.
_SUBSETS = (
    _Subset(
        name="afr_caqtls",
        tsv="Afr.CaQTLS.tsv",
        genome="GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta",
        chrom_col="chr_hg38",
        pos_col="pos_hg38",
        ref_col="allele1",
        alt_col="allele2",
        label_col="label",
        sig_labels=(1,),
        ctrl_labels=(0,),
        filter_cols=("IsUsed", "in_peaks"),
    ),
    _Subset(
        name="yoruban_dsqtls",
        tsv="yoruban.dsqtls.benchmarking.tsv",
        genome="male.hg19.fa",
        chrom_col="var.chrom",
        pos_col="var.pos",
        ref_col="var.allele1",
        alt_col="var.allele2",
        label_col="var.label",
        sig_labels=(1,),
        ctrl_labels=(-1,),
        filter_cols=("var.isused",),
    ),
)


class Task5VariantEffect(DartEvalTask):
    """Zero-shot variant-effect prediction (DART-Eval Task 5).

    For each QTL variant we extract a `window`-bp reference window from the genome
    and the matching alternate window, score both with the model's per-token NLL,
    and take `|NLL(ref) - NLL(alt)|` as the predicted disruption magnitude. AUROC /
    AUPRC then measure how well that magnitude separates significant QTLs from
    controls — the upstream `get_precision_recall_auc(ctrl, sig)` metric. The signal
    is only meaningful for a model whose NLL is informative (causal / compressing
    LMs); a fully bidirectional MLM can copy its input and gives a flat score.
    """

    name: ClassVar[str] = "task5_variant_effect"
    repo_subdir: ClassVar[str] = "src/dnalm_bench/task_3_4_variant_effect"

    def __init__(
        self,
        data_dir: str | Path,
        *,
        window: int = 512,
        max_samples: int | None = None,
        chromosomes: list[str] | None = None,
    ) -> None:
        super().__init__(data_dir, max_samples=max_samples, chromosomes=chromosomes)
        self.window = window

    def _paths(self, sub: _Subset) -> tuple[Path, Path]:
        tsv = self.synapse / "task_5_variant_effect_prediction" / "input_data" / sub.tsv
        genome = self.synapse / "refs" / sub.genome
        if not tsv.exists() or not genome.exists():
            raise FileNotFoundError(
                f"DART-Eval Task 5 {sub.name}: expected {tsv} and {genome}. "
                "Run `python -m evaluators.dart_eval.download` (needs SYNAPSE_AUTH_TOKEN)."
            )
        return tsv, genome

    @torch.no_grad()
    def evaluate(self, model: Model) -> dict[str, float]:
        try:
            import pandas as pd
            import pyfaidx
            from sklearn.metrics import average_precision_score, roc_auc_score
        except ImportError as e:
            raise RuntimeError("Install with: uv pip install pyfaidx scikit-learn pandas") from e
        inputs = [(sub, *self._paths(sub)) for sub in _SUBSETS]  # fails fast if not downloaded
        model.eval()
        out: dict[str, float] = {}
        for sub, tsv, genome_path in inputs:
            df = pd.read_csv(tsv, sep="\t")
            for col in sub.filter_cols:
                series = df[col]
                if series.dtype == object:  # tolerate "True"/"False" strings
                    series = series.astype(str).str.strip().str.lower().isin({"true", "1", "t"})
                df = df[series.astype(bool)]
            if self.max_samples is not None:
                df = df.head(self.max_samples)
            fa = pyfaidx.Fasta(str(genome_path))
            ext = self.window // 2
            logger.info(
                f"task5_variant_effect/{sub.name} | variants={len(df)} "
                f"window={self.window} tsv={tsv.name} genome={genome_path.name}"
            )
            scores: list[float] = []
            labels: list[int] = []
            t_start = time.perf_counter()
            for _, row in df.iterrows():
                chrom = str(row[sub.chrom_col])
                if chrom not in fa:
                    continue
                if self.chromosomes is not None and chrom not in self.chromosomes:
                    continue
                pos = int(row[sub.pos_col]) - 1  # TSVs are 1-based
                ref, alt = str(row[sub.ref_col]).upper(), str(row[sub.alt_col]).upper()
                left = str(fa[chrom][max(pos - ext, 0) : pos]).upper()
                right = str(fa[chrom][pos + 1 : pos + ext]).upper()
                ref_nll = masked_pseudo_nll(model, left + ref + right)
                alt_nll = masked_pseudo_nll(model, left + alt + right)
                scores.append(abs(ref_nll - alt_nll))
                labels.append(int(row[sub.label_col]))
                if len(scores) % _LOG_EVERY == 0:
                    elapsed = time.perf_counter() - t_start
                    rate = len(scores) / elapsed if elapsed else 0.0
                    logger.info(
                        f"task5_variant_effect/{sub.name} | scored {len(scores)}/{len(df)} "
                        f"elapsed={elapsed:.1f}s rate={rate:.1f}/s"
                    )
            fa.close()
            sig = [s for s, y in zip(scores, labels, strict=True) if y in sub.sig_labels]
            ctrl = [s for s, y in zip(scores, labels, strict=True) if y in sub.ctrl_labels]
            if not sig or not ctrl:
                logger.warning(f"{sub.name}: sig={len(sig)} ctrl={len(ctrl)}; no metric")
                continue
            y_true = [0] * len(ctrl) + [1] * len(sig)
            y_score = ctrl + sig
            auroc = float(roc_auc_score(y_true, y_score))
            auprc = float(average_precision_score(y_true, y_score))
            logger.info(
                f"{sub.name} | sig={len(sig)} ctrl={len(ctrl)} | auroc={auroc:.4f} auprc={auprc:.4f}"
            )
            out[f"{sub.name}/auroc"] = auroc
            out[f"{sub.name}/auprc"] = auprc
        if not out:
            raise RuntimeError("DART-Eval Task 5: no QTL subset produced a metric")
        return out
