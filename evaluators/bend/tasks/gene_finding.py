from typing import ClassVar

from evaluators.bend.tasks.chunked import ChunkedBendTask


class GeneFinding(ChunkedBendTask):
    """BEND gene-structure annotation — 9-class per-nucleotide labels, MCC metric.

    Per-nucleotide labels (`gene_finding.hdf5`) are voted to a per-chunk majority
    class; a multinomial linear probe is scored by Matthews correlation, BEND's
    headline gene_finding metric. The `valid` split folds into train; `test`
    stays held out.
    """

    name: ClassVar[str] = "gene_finding"
    BED_FILE: ClassVar[str] = "gene_finding.bed"
    HDF5_FILE: ClassVar[str] = "gene_finding.hdf5"
    N_CLASSES: ClassVar[int] = 9
    METRIC: ClassVar[str] = "mcc"
    LABELS_BINNED: ClassVar[bool] = False
    TEST_SPLITS: ClassVar[frozenset[str]] = frozenset({"test"})
