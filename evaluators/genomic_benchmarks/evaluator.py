from __future__ import annotations

from pathlib import Path

from evaluators.base import Evaluator as BaseEvaluator
from evaluators.base import Task
from evaluators.genomic_benchmarks.tasks import ALL


class Evaluator(BaseEvaluator):
    def __init__(
        self,
        data_dir: str | Path = "outputs/benchmarks/genomic_benchmarks",
        max_seq_length: int = 512,
        task_names: list[str] | None = None,
        scoring: str = "single",
        max_samples: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.max_seq_length = max_seq_length
        self.task_names = task_names
        self.scoring = scoring
        self.max_samples = max_samples

    def download(self) -> None:
        from evaluators.genomic_benchmarks.download import download

        download(self.data_dir)

    def prepare(self) -> None:
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Run download() first; {self.data_dir} missing")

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
        return [
            t(
                data_dir=self.data_dir,
                max_seq_length=self.max_seq_length,
                scoring=self.scoring,
                max_samples=self.max_samples,
            )
            for t in chosen
        ]
