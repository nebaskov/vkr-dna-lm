from typing import ClassVar

from evaluators.nt_benchmarks.tasks.base import NTTask


class PromoterAll(NTTask):
    name: ClassVar[str] = "promoter_all"
    config: ClassVar[str] = "promoter_all"
