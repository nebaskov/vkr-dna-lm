from evaluators.bend.tasks.base import BendTask
from evaluators.bend.tasks.chromatin_accessibility import ChromatinAccessibility
from evaluators.bend.tasks.chunked import ChunkedBendTask
from evaluators.bend.tasks.cpg_methylation import CpGMethylation
from evaluators.bend.tasks.enhancer_annotation import EnhancerAnnotation
from evaluators.bend.tasks.gene_finding import GeneFinding
from evaluators.bend.tasks.histone_modification import HistoneModification
from evaluators.bend.tasks.splice_site import SpliceSite
from evaluators.bend.tasks.variant_effect import VariantEffect

ALL: list[type[BendTask]] = [
    GeneFinding,
    EnhancerAnnotation,
    ChromatinAccessibility,
    HistoneModification,
    CpGMethylation,
    SpliceSite,
    VariantEffect,
]

__all__ = [
    "ALL",
    "BendTask",
    "ChromatinAccessibility",
    "ChunkedBendTask",
    "CpGMethylation",
    "EnhancerAnnotation",
    "GeneFinding",
    "HistoneModification",
    "SpliceSite",
    "VariantEffect",
]
