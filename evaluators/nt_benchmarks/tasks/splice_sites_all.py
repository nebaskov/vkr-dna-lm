from typing import ClassVar

from evaluators.nt_benchmarks.tasks.base import NTTask


class SpliceSitesAll(NTTask):
    name: ClassVar[str] = "splice_sites_all"
    config: ClassVar[str] = "splice_sites_all"
