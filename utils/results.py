"""Persist eval-run metrics to JSON and load them back for reports.

One file per eval run lives at `<out_dir>/eval_results.json`, where
`<out_dir>` is the Hydra run dir (`outputs/runs/<run_id>/`). The file is
written even when evaluation fails — then `metrics` is `{}` and `error`
holds the exception repr — so a run always leaves a record behind.
Stdlib-only (plus loguru) so importing this from `main.py` does not drag
pandas/matplotlib into the train path.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger
from trackers.base import Tracker

RESULTS_FILE = "eval_results.json"
DEFAULT_RUNS_DIR = Path("outputs/runs")


def dump_eval_results(
    out_dir: str | Path,
    *,
    run_id: str,
    model: str,
    benchmark: str,
    checkpoint: str | None,
    iter_num: int | None,
    metrics: dict[str, float],
    error: str | None = None,
) -> Path:
    """Write one eval run's metrics + metadata (and any `error`) as JSON; return its path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / RESULTS_FILE
    payload: dict[str, Any] = {
        "run_id": run_id,
        "model": model,
        "benchmark": benchmark,
        "checkpoint": checkpoint,
        "iter_num": iter_num,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": dict(metrics),
        "error": error,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    logger.info(f"eval results → {path}" + (f" (error: {error})" if error else ""))
    return path


def run_and_record(
    evaluate: Callable[[], dict[str, float]],
    out_dir: str | Path,
    *,
    run_id: str,
    model: str,
    benchmark: str,
    checkpoint: str | None,
    iter_num: int | None,
    tracker: Tracker,
) -> dict[str, float]:
    """Run `evaluate()` inside a tracker run, always persisting results + closing the run.

    On failure the JSON records `error` and the exception re-propagates, so the
    process exit code stays honest while a record is still left on disk.
    """
    metrics: dict[str, float] = {}
    error: str | None = None
    try:
        tracker.start_run(name=run_id)
        metrics = evaluate()
        tracker.log_metrics(metrics, step=0)
        return metrics
    except Exception as exc:
        error = repr(exc)
        logger.exception(f"eval failed for {benchmark}")
        raise
    finally:
        dump_eval_results(
            out_dir,
            run_id=run_id,
            model=model,
            benchmark=benchmark,
            checkpoint=checkpoint,
            iter_num=iter_num,
            metrics=metrics,
            error=error,
        )
        tracker.finish()


def load_eval_results(runs_dir: str | Path = DEFAULT_RUNS_DIR) -> list[dict[str, Any]]:
    """Collect every `eval_results.json` under `runs_dir`; skip malformed.

    Returns the records newest-first by their `timestamp` field. Missing
    `runs_dir` is not an error — returns an empty list.
    """
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob(f"*/{RESULTS_FILE}")):
        try:
            out.append(json.loads(path.read_text()))
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"skipping unreadable {path}: {e}")
    out.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
    return out
