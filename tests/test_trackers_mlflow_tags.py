from __future__ import annotations

from unittest.mock import patch

import pytest


@pytest.fixture
def tracker_cls(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs" / "mlflow").mkdir(parents=True, exist_ok=True)
    from trackers.mlflow import Tracker

    return Tracker


def _patch_experiment(mlflow_mod, client_mod) -> None:
    client_mod.return_value.get_experiment_by_name.return_value = type(
        "E", (), {"experiment_id": "1", "artifact_location": "x", "name": "t"}
    )()


def test_init_time_tags_propagate_to_start_run(tracker_cls):
    with (
        patch("trackers.mlflow.tracker.mlflow") as mlflow_mod,
        patch("trackers.mlflow.tracker.MlflowClient") as client_mod,
    ):
        _patch_experiment(mlflow_mod, client_mod)
        t = tracker_cls(experiment="t", tags={"git_sha": "abc", "cell_tag": "x__seed42"})
        t.start_run(name="run-1")
        _, kwargs = mlflow_mod.start_run.call_args
        assert kwargs["tags"] == {"git_sha": "abc", "cell_tag": "x__seed42"}
        assert kwargs["run_name"] == "run-1"


def test_call_site_tags_override_init_tags(tracker_cls):
    with (
        patch("trackers.mlflow.tracker.mlflow") as mlflow_mod,
        patch("trackers.mlflow.tracker.MlflowClient") as client_mod,
    ):
        _patch_experiment(mlflow_mod, client_mod)
        t = tracker_cls(experiment="t", tags={"shared": "from-init", "only-init": "1"})
        t.start_run(name=None, tags={"shared": "from-call", "only-call": "2"})
        _, kwargs = mlflow_mod.start_run.call_args
        assert kwargs["tags"] == {
            "shared": "from-call",
            "only-init": "1",
            "only-call": "2",
        }


def test_remote_uri_does_not_mkdir_artifact_root(tracker_cls, tmp_path):
    with (
        patch("trackers.mlflow.tracker.mlflow"),
        patch("trackers.mlflow.tracker.MlflowClient") as client_mod,
    ):
        _patch_experiment(None, client_mod)
        artifact_uri = "s3://some-bucket/mlflow/artifacts"
        tracker_cls(
            tracking_uri="http://mlflow.example.com:5000",
            artifact_root=artifact_uri,
            experiment="t",
        )
        # nothing local was created for the s3 root
        assert not (tmp_path / "s3:").exists()
