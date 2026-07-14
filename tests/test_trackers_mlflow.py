from __future__ import annotations

from unittest.mock import patch

import pytest


@pytest.fixture
def tracker_cls(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs" / "mlflow").mkdir(parents=True, exist_ok=True)
    from trackers.mlflow import Tracker

    return Tracker


def test_mlflow_tracker_init_creates_dirs(tracker_cls, tmp_path):
    with (
        patch("trackers.mlflow.tracker.mlflow") as mlflow_mod,
        patch("trackers.mlflow.tracker.MlflowClient") as client_mod,
    ):
        client_mod.return_value.get_experiment_by_name.return_value = None
        client_mod.return_value.create_experiment.return_value = "1"
        client_mod.return_value.get_experiment.return_value.experiment_id = "1"
        client_mod.return_value.get_experiment.return_value.artifact_location = (
            "outputs/mlflow/artifacts"
        )

        tracker_cls(
            tracking_uri="sqlite:///outputs/mlflow/db.sqlite",
            experiment="t",
            artifact_root="outputs/mlflow/artifacts",
        )
        mlflow_mod.set_tracking_uri.assert_called_once_with("sqlite:///outputs/mlflow/db.sqlite")
        assert (tmp_path / "outputs" / "mlflow" / "artifacts").exists()


def test_mlflow_tracker_log_metrics_filters_nonfinite(tracker_cls):
    with (
        patch("trackers.mlflow.tracker.mlflow") as mlflow_mod,
        patch("trackers.mlflow.tracker.MlflowClient") as client_mod,
    ):
        client_mod.return_value.get_experiment_by_name.return_value = type(
            "E", (), {"experiment_id": "1", "artifact_location": "x", "name": "t"}
        )()
        t = tracker_cls(experiment="t")
        t.log_metrics({"loss": 0.5, "nan": float("nan"), "inf": float("inf")}, step=3)
        ((called,), called_kwargs) = mlflow_mod.log_metrics.call_args
        assert called == {"loss": 0.5}
        assert called_kwargs["step"] == 3
