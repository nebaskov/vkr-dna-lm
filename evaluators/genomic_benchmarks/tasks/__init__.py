from evaluators.genomic_benchmarks.tasks.base import GenomicBenchmarksTask
from evaluators.genomic_benchmarks.tasks.human_enhancers_cohn import HumanEnhancersCohn
from evaluators.genomic_benchmarks.tasks.human_enhancers_ensembl import HumanEnhancersEnsembl
from evaluators.genomic_benchmarks.tasks.human_ensembl_regulatory import HumanEnsemblRegulatory
from evaluators.genomic_benchmarks.tasks.human_nontata_promoters import HumanNonTataPromoters
from evaluators.genomic_benchmarks.tasks.human_ocr_ensembl import HumanOcrEnsembl

ALL = [
    HumanNonTataPromoters,
    HumanEnhancersCohn,
    HumanEnhancersEnsembl,
    HumanEnsemblRegulatory,
    HumanOcrEnsembl,
]

__all__ = [
    "ALL",
    "GenomicBenchmarksTask",
    "HumanEnhancersCohn",
    "HumanEnhancersEnsembl",
    "HumanEnsemblRegulatory",
    "HumanNonTataPromoters",
    "HumanOcrEnsembl",
]
