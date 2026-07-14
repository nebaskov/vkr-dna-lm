from __future__ import annotations

from pathlib import Path
from typing import Any

import wandb

from trackers.base import Tracker as BaseTracker


class Tracker(BaseTracker):
    def __init__(
        self,
        project: str,
        entity: str | None = None,
        tags: list[str] | None = None,
    ) -> None:
        self.project = project
        self.entity = entity
        self.tags = tags
        self._run: Any = None

    def start_run(
        self,
        name: str | None = None,
        tags: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        wandb_tags = [f"{k}={v}" for k, v in tags.items()] if tags else self.tags
        self._run = wandb.init(
            project=self.project,
            entity=self.entity,
            name=name,
            tags=wandb_tags,
            config=params or {},
            reinit=True,
        )

    def log_params(self, params: dict[str, Any]) -> None:
        if self._run is not None:
            self._run.config.update(params, allow_val_change=True)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        if self._run is not None:
            self._run.log(metrics, step=step)

    def log_artifact(self, path: str | Path, subdir: str | None = None) -> None:
        if self._run is None:
            return
        run_name = getattr(self._run, "name", None) or "run"
        artifact_name = f"{run_name}-{Path(path).stem}"
        artifact = wandb.Artifact(name=artifact_name, type=subdir or "artifact")
        artifact.add_file(str(path))
        self._run.log_artifact(artifact)

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None
