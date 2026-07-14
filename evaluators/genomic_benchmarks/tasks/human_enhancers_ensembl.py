from typing import ClassVar

from evaluators.genomic_benchmarks.tasks.base import GenomicBenchmarksTask


class HumanEnhancersEnsembl(GenomicBenchmarksTask):
    name: ClassVar[str] = "human_enhancers_ensembl"
    dataset: ClassVar[str] = "human_enhancers_ensembl"
