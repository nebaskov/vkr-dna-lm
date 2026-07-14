from typing import ClassVar

from evaluators.genomic_benchmarks.tasks.base import GenomicBenchmarksTask


class HumanOcrEnsembl(GenomicBenchmarksTask):
    name: ClassVar[str] = "human_ocr_ensembl"
    dataset: ClassVar[str] = "human_ocr_ensembl"
