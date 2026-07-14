from typing import ClassVar

from evaluators.bend.tasks.chunked import ChunkedBendTask


class EnhancerAnnotation(ChunkedBendTask):
    """BEND enhancer annotation — binary per-128bp-bin labels, AUPRC metric.

    Each 100 kb region carries 782 per-128bp-bin labels (`enhancer_annotation.hdf5`).
    BEND splits the regions into 10 cross-validation partitions; this single-probe
    realization holds out `part10` as the test set and trains on `part1`-`part9`.
    AUPRC suits the heavily negative-skewed bin labels — BEND's enhancer metric.
    """

    name: ClassVar[str] = "enhancer_annotation"
    BED_FILE: ClassVar[str] = "enhancer_annotation.bed"
    HDF5_FILE: ClassVar[str] = "enhancer_annotation.hdf5"
    N_CLASSES: ClassVar[int] = 2
    METRIC: ClassVar[str] = "auprc"
    LABELS_BINNED: ClassVar[bool] = True
    TEST_SPLITS: ClassVar[frozenset[str]] = frozenset({"part10"})
