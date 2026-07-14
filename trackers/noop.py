from __future__ import annotations

from pathlib import Path
from typing import Any

from trackers.base import Tracker as BaseTracker


class Tracker(BaseTracker):
    def start_run(
        self,
        name: str | None = None,
        tags: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        return None

    def log_params(self, params: dict[str, Any]) -> None:
        return None

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        return None

    def log_artifact(self, path: str | Path, subdir: str | None = None) -> None:
        return None

    def finish(self) -> None:
        return None
