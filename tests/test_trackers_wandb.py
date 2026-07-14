from __future__ import annotations

from unittest.mock import MagicMock, patch


def test_wandb_tracker_start_run_calls_init():
    with patch("trackers.wandb.tracker.wandb") as wandb_mod:
        wandb_mod.init.return_value = MagicMock()
        from trackers.wandb import Tracker

        t = Tracker(project="p", entity="e", tags=["x"])
        t.start_run(name="run1", params={"lr": 1e-3})
        wandb_mod.init.assert_called_once()
        kwargs = wandb_mod.init.call_args.kwargs
        assert kwargs["project"] == "p"
        assert kwargs["name"] == "run1"
        assert kwargs["config"] == {"lr": 1e-3}


def test_wandb_tracker_log_metrics_forwarded():
    with patch("trackers.wandb.tracker.wandb") as wandb_mod:
        run = MagicMock()
        wandb_mod.init.return_value = run
        from trackers.wandb import Tracker

        t = Tracker(project="p")
        t.start_run(name="x")
        t.log_metrics({"loss": 0.1}, step=2)
        run.log.assert_called_once_with({"loss": 0.1}, step=2)
        t.finish()
        run.finish.assert_called_once()
