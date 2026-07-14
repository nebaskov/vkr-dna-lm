from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class Tracker(ABC):
    """Experiment tracker plug-in.

    Concrete subclasses wrap MLflow, WandB, or other backends. Trainers
    hold a `Tracker` reference and never import the underlying library
    directly.
    """

    @abstractmethod
    def start_run(
        self,
        name: str | None = None,
        tags: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Begin a new run.

        Args:
            name: optional run name shown in the tracker UI.
            tags: free-form tag dict logged once.
            params: hyperparameter dict logged as the run's config.
        """

    @abstractmethod
    def log_params(self, params: dict[str, Any]) -> None:
        """Log a flat dict of hyperparameters."""

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Log scalar metrics at training step `step`."""

    @abstractmethod
    def log_artifact(self, path: str | Path, subdir: str | None = None) -> None:
        """Upload a file artifact, optionally namespaced by `subdir`."""

    @abstractmethod
    def finish(self) -> None:
        """End the active run and flush pending data."""
