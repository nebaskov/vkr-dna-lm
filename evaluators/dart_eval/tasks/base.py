from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar

from models.base import Model

from evaluators.base import Task


# Patel 2024 -- DART-Eval regulatory DNA benchmark (patel2024dart).
class DartEvalTask(Task):
    repo_subdir: ClassVar[str]

    def __init__(
        self,
        data_dir: str | Path,
        *,
        max_samples: int | None = None,
        chromosomes: Iterable[str] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.repo = self.data_dir / "repo"
        self.synapse = self.data_dir / "synapse"
        self.max_samples = max_samples
        # Restrict coordinate-based tasks (1/2/5) to these chromosomes — a fast
        # eval knob. The h5-packaged supervised tasks (3/4) ignore it.
        self.chromosomes = frozenset(chromosomes) if chromosomes else None

    def evaluate(self, model: Model) -> dict[str, float]:
        raise NotImplementedError(
            f"{self.name} requires task-specific likelihood scoring; see "
            f"{self.repo}/{self.repo_subdir} for input format and scoring scripts."
        )
