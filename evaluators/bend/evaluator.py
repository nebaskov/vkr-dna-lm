from __future__ import annotations

from pathlib import Path

from evaluators.base import Evaluator as BaseEvaluator
from evaluators.base import Task
from evaluators.bend.tasks import ALL


class Evaluator(BaseEvaluator):
    def __init__(
        self,
        data_dir: str | Path = "outputs/benchmarks/bend",
        task_names: list[str] | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.task_names = task_names
        self.max_samples = max_samples

    def download(self) -> None:
        from evaluators.bend.download import download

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
        return [t(data_dir=self.data_dir, max_samples=self.max_samples) for t in chosen]
