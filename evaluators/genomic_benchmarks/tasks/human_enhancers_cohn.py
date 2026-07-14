from typing import ClassVar

from evaluators.genomic_benchmarks.tasks.base import GenomicBenchmarksTask


class HumanEnhancersCohn(GenomicBenchmarksTask):
    name: ClassVar[str] = "human_enhancers_cohn"
    dataset: ClassVar[str] = "human_enhancers_cohn"
