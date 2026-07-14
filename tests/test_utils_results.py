from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from utils.results import RESULTS_FILE, dump_eval_results, load_eval_results, run_and_record


def test_dump_round_trip(tmp_path: Path):
    out = tmp_path / "2026-01-01_00-00-00_char"
    path = dump_eval_results(
        out,
        run_id="r1",
        model="char",
        benchmark="genomic_benchmarks",
        checkpoint="outputs/runs/r1/checkpoints/iter_010.pt",
        iter_num=10,
        metrics={"t1/accuracy": 0.5, "t2/accuracy": 0.7},
    )
    assert path == out / RESULTS_FILE
    data = json.loads(path.read_text())
    assert data["run_id"] == "r1"
    assert data["model"] == "char"
    assert data["iter_num"] == 10
    assert data["metrics"]["t1/accuracy"] == 0.5
    assert data["error"] is None
    assert "timestamp" in data
    assert "T" in data["timestamp"]


def test_dump_records_error(tmp_path: Path):
    path = dump_eval_results(
        tmp_path / "r",
        run_id="r",
        model="char",
        benchmark="dart_eval",
        checkpoint=None,
        iter_num=None,
        metrics={},
        error="NotImplementedError('scoring not wired')",
    )
    data = json.loads(path.read_text())
    assert data["metrics"] == {}
    assert "NotImplementedError" in data["error"]


def test_run_and_record_success(tmp_path: Path):
    tracker = MagicMock()
    out = run_and_record(
        lambda: {"t/accuracy": 0.9},
        tmp_path / "run",
        run_id="run",
        model="char",
        benchmark="genomic_benchmarks",
        checkpoint="ckpt.pt",
        iter_num=5,
        tracker=tracker,
    )
    assert out == {"t/accuracy": 0.9}
    tracker.start_run.assert_called_once_with(name="run")
    tracker.log_metrics.assert_called_once_with({"t/accuracy": 0.9}, step=0)
    tracker.finish.assert_called_once()
    data = json.loads((tmp_path / "run" / RESULTS_FILE).read_text())
    assert data["metrics"] == {"t/accuracy": 0.9}
    assert data["error"] is None


def test_run_and_record_failure_still_persists_and_reraises(tmp_path: Path):
    tracker = MagicMock()

    def boom() -> dict[str, float]:
        raise RuntimeError("kaboom")

    with pytest.raises(RuntimeError, match="kaboom"):
        run_and_record(
            boom,
            tmp_path / "run",
            run_id="run",
            model="char",
            benchmark="bend",
            checkpoint=None,
            iter_num=None,
            tracker=tracker,
        )
    tracker.finish.assert_called_once()
    tracker.log_metrics.assert_not_called()
    data = json.loads((tmp_path / "run" / RESULTS_FILE).read_text())
    assert data["metrics"] == {}
    assert "kaboom" in data["error"]


def test_load_collects_skip_malformed(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    dump_eval_results(
        runs / "a",
        run_id="a",
        model="char",
        benchmark="b",
        checkpoint=None,
        iter_num=1,
        metrics={"t/acc": 0.1},
    )
    dump_eval_results(
        runs / "b",
        run_id="b",
        model="bpe",
        benchmark="b",
        checkpoint=None,
        iter_num=2,
        metrics={"t/acc": 0.2},
    )
    (runs / "c").mkdir()
    (runs / "c" / RESULTS_FILE).write_text("{not valid json")
    got = load_eval_results(runs)
    assert {r["run_id"] for r in got} == {"a", "b"}


def test_load_missing_dir(tmp_path: Path):
    assert load_eval_results(tmp_path / "does_not_exist") == []
