from typing import ClassVar

from evaluators.nt_benchmarks.tasks.base import NTTask


class Enhancers(NTTask):
    name: ClassVar[str] = "enhancers"
    config: ClassVar[str] = "enhancers"
