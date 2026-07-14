from typing import ClassVar

from evaluators.nt_benchmarks.tasks.base import NTTask


class H3K4me3(NTTask):
    name: ClassVar[str] = "H3K4me3"
    config: ClassVar[str] = "H3K4me3"
