from evaluators.nt_benchmarks.tasks.base import NTTask
from evaluators.nt_benchmarks.tasks.enhancers import Enhancers
from evaluators.nt_benchmarks.tasks.h3k4me3 import H3K4me3
from evaluators.nt_benchmarks.tasks.promoter_all import PromoterAll
from evaluators.nt_benchmarks.tasks.splice_sites_all import SpliceSitesAll

ALL = [PromoterAll, Enhancers, SpliceSitesAll, H3K4me3]

__all__ = ["ALL", "Enhancers", "H3K4me3", "NTTask", "PromoterAll", "SpliceSitesAll"]
