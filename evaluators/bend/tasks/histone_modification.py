from typing import ClassVar

from evaluators.bend.tasks.base import BendTask


class HistoneModification(BendTask):
    name: ClassVar[str] = "histone_modification"
    BED_FILE: ClassVar[str] = "histone_modification.bed"
    GENOME_FILE: ClassVar[str] = "GRCh37.no-chr.fa"
    LABELS: ClassVar[int] = 18
