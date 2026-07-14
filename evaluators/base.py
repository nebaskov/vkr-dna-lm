from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import ClassVar

from loguru import logger
from models.base import Model


class Task(ABC):
    """Single benchmark task — loads inputs, scores predictions.

    Subclasses live under `evaluators/<benchmark>/tasks/`, one file per
    task (see AGENTS.md doctrine).

    Attributes:
        name: stable task identifier used as a metric prefix.
    """

    name: ClassVar[str]

    @abstractmethod
    def evaluate(self, model: Model) -> dict[str, float]:
        """Score `model` on this task and return `{metric_name: value}`."""


class Evaluator(ABC):
    """Container that downloads a benchmark and exposes its tasks."""

    @abstractmethod
    def download(self) -> None:
        """Fetch the benchmark from source into `data_dir`."""

    @abstractmethod
    def prepare(self) -> None:
        """Validate / index the downloaded data; raise if missing."""

    @abstractmethod
    def tasks(self) -> list[Task]:
        """Return the (optionally filtered) list of `Task` instances."""

    def evaluate(self, model: Model) -> dict[str, float]:
        """Run every task and merge results, prefixing metrics with `<task>/`.

        A task that raises is logged and skipped so one failure doesn't sink the
        whole run; if *every* task fails the first exception is re-raised. Each
        task is timed and bracketed by start/done log lines.
        """
        out: dict[str, float] = {}
        errors: list[BaseException] = []
        tasks = self.tasks()
        logger.info(f"{type(self).__module__}: {len(tasks)} task(s) to run")
        for i, task in enumerate(tasks, 1):
            logger.info(f"[{i}/{len(tasks)}] {task.name}: start")
            t0 = time.perf_counter()
            try:
                metrics = task.evaluate(model)
                dt = time.perf_counter() - t0
                logger.info(f"[{i}/{len(tasks)}] {task.name}: done in {dt:.1f}s | {metrics}")
                for k, v in metrics.items():
                    out[f"{task.name}/{k}"] = v
            except NotImplementedError as exc:
                # known stub — one-line warning, no traceback, doesn't count as failure
                logger.warning(f"[{i}/{len(tasks)}] {task.name}: skipped — {exc}")
            except Exception as exc:
                dt = time.perf_counter() - t0
                logger.exception(f"[{i}/{len(tasks)}] {task.name}: failed after {dt:.1f}s")
                errors.append(exc)
        if errors and len(errors) == len(tasks):
            raise errors[0]
        return out
