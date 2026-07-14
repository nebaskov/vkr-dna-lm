from __future__ import annotations

from pathlib import Path
from typing import Any

from evaluators.base import Evaluator as BaseEvaluator
from evaluators.base import Task
from evaluators.dart_eval.tasks import ALL


class Evaluator(BaseEvaluator):
    def __init__(
        self,
        data_dir: str | Path = "outputs/benchmarks/dart_eval",
        task_names: list[str] | None = None,
        max_samples: int | None = None,
        chromosomes: list[str] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.task_names = task_names
        self.max_samples = max_samples
        self.chromosomes = chromosomes

    def download(self) -> None:
        from evaluators.dart_eval.download import download

        download(self.data_dir)

    def prepare(self) -> None:
        if not (self.data_dir / "repo").exists():
            raise FileNotFoundError(f"Run download() first; {self.data_dir}/repo missing")

    def tasks(self) -> list[Task]:
        chosen = ALL
        if self.task_names is not None:
            available = {t.name for t in ALL}
            unknown = set(self.task_names) - available
            if unknown:
                raise ValueError(
                    f"unknown task_names: {sorted(unknown)} (available: {sorted(available)})"
                )
            chosen = [t for t in ALL if t.name in set(self.task_names)]
        # max_samples=None lets each task keep its own cap default (Task 2's
        # 50-motif cap, the supervised tasks' probe-set cap); a set value
        # overrides it uniformly. chromosomes restricts the coordinate tasks.
        kwargs: dict[str, Any] = {}
        if self.max_samples is not None:
            kwargs["max_samples"] = self.max_samples
        if self.chromosomes is not None:
            kwargs["chromosomes"] = self.chromosomes
        return [t(data_dir=self.data_dir, **kwargs) for t in chosen]
