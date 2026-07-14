from typing import ClassVar

from evaluators.bend.tasks.base import BendTask


class CpGMethylation(BendTask):
    name: ClassVar[str] = "cpg_methylation"
    BED_FILE: ClassVar[str] = "cpg_methylation.bed"
    GENOME_FILE: ClassVar[str] = "GRCh37.no-chr.fa"
    LABELS: ClassVar[int] = 7
