from typing import ClassVar

from evaluators.genomic_benchmarks.tasks.base import GenomicBenchmarksTask


class HumanNonTataPromoters(GenomicBenchmarksTask):
    name: ClassVar[str] = "human_nontata_promoters"
    dataset: ClassVar[str] = "human_nontata_promoters"
