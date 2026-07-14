from typing import ClassVar

from evaluators.bend.tasks.base import BendTask


class SpliceSite(BendTask):
    """BEND splice-site scaffold — not wired: no splice-site data on the ERDA share.

    `BED_FILE` is left unset, so `evaluate()` raises `NotImplementedError`. The
    BEND ERDA mirror (`evaluators/bend/download.py`) ships no `data/splice_site/`
    directory; there is nothing to score until that data appears upstream.
    """

    name: ClassVar[str] = "splice_site"
