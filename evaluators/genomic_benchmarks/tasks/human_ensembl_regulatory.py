from typing import ClassVar

from evaluators.genomic_benchmarks.tasks.base import GenomicBenchmarksTask


class HumanEnsemblRegulatory(GenomicBenchmarksTask):
    """3-class regulatory-element classification: enhancer / ocr / promoter."""

    name: ClassVar[str] = "human_ensembl_regulatory"
    dataset: ClassVar[str] = "human_ensembl_regulatory"
    n_classes: ClassVar[int] = 3
