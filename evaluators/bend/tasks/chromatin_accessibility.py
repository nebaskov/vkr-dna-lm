from typing import ClassVar

from evaluators.bend.tasks.base import BendTask


class ChromatinAccessibility(BendTask):
    name: ClassVar[str] = "chromatin_accessibility"
    BED_FILE: ClassVar[str] = "chromatin_accessibility.bed"
    GENOME_FILE: ClassVar[str] = "GRCh37.no-chr.fa"
    LABELS: ClassVar[int] = 125
