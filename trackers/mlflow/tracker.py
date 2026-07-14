from __future__ import annotations

import logging
import math
import sqlite3
from pathlib import Path
from typing import Any

import mlflow
from loguru import logger
from mlflow.exceptions import MlflowException, RestException
from mlflow.tracking import MlflowClient
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from trackers.base import Tracker as BaseTracker

# RestException covers HTTP server flakes against a remote MLflow.
_RETRY_EXC = (sqlite3.OperationalError, RestException, MlflowException, OSError)
_REMOTE_SCHEMES = ("http://", "https://", "s3://", "gs://", "azure://")
_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    retry=retry_if_exception_type(_RETRY_EXC),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)


class Tracker(BaseTracker):
    def __init__(
        self,
        tracking_uri: str = "sqlite:///outputs/mlflow/db.sqlite",
        experiment: str = "default",
        artifact_root: str | None = "outputs/mlflow/artifacts",
        log_checkpoints: bool = False,
        tags: dict[str, str] | None = None,
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment = experiment
        self.artifact_root = artifact_root
        self.log_checkpoints = log_checkpoints
        self.tags: dict[str, str] = {str(k): str(v) for k, v in (tags or {}).items()}
        self._run_active = False
        self._experiment_id: str | None = None

        if self.artifact_root and not self._is_remote(self.artifact_root):
            Path(self.artifact_root).mkdir(parents=True, exist_ok=True)
        sqlite_path = self._sqlite_path(tracking_uri)
        if sqlite_path:
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        mlflow.set_tracking_uri(self.tracking_uri)
        client = MlflowClient()
        exp = client.get_experiment_by_name(self.experiment)
        if exp is None:
            eid = client.create_experiment(self.experiment, artifact_location=self.artifact_root)
            exp = client.get_experiment(eid)
            logger.info(
                f"mlflow: created experiment {self.experiment} "
                f"(id={exp.experiment_id}) artifacts={exp.artifact_location}"
            )
        self._experiment_id = exp.experiment_id

    @staticmethod
    def _sqlite_path(uri: str) -> Path | None:
        if not uri.startswith("sqlite:///"):
            return None
        return Path(uri.removeprefix("sqlite:///"))

    @staticmethod
    def _is_remote(uri: str) -> bool:
        return uri.startswith(_REMOTE_SCHEMES)

    @_retry
    def start_run(
        self,
        name: str | None = None,
        tags: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        merged = dict(self.tags)
        if tags:
            merged.update({str(k): str(v) for k, v in tags.items()})
        mlflow.start_run(experiment_id=self._experiment_id, run_name=name, tags=merged)
        self._run_active = True
        if params:
            self.log_params(params)

    @_retry
    def log_params(self, params: dict[str, Any]) -> None:
        clean: dict[str, str] = {}
        for k, v in params.items():
            if v is None:
                continue
            sv = str(v)
            if len(sv) > 250:
                sv = sv[:247] + "..."
            clean[k] = sv
        if clean:
            mlflow.log_params(clean)

    @_retry
    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        clean = {
            k.replace("/", "_").replace(" ", "_"): float(v)
            for k, v in metrics.items()
            if isinstance(v, int | float) and math.isfinite(float(v))
        }
        if clean:
            mlflow.log_metrics(clean, step=step)

    @_retry
    def log_artifact(self, path: str | Path, subdir: str | None = None) -> None:
        artifact_path = subdir.lstrip("/") if subdir else None
        if artifact_path and ".." in Path(artifact_path).parts:
            raise ValueError(f"unsafe artifact subdir: {subdir!r}")
        mlflow.log_artifact(str(path), artifact_path=artifact_path)

    @_retry
    def finish(self) -> None:
        if self._run_active:
            mlflow.end_run()
            self._run_active = False
