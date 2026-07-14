from trackers.noop import Tracker


def test_noop_tracker_round_trip(tmp_path):
    t = Tracker()
    t.start_run(name="x", tags={"k": "v"}, params={"lr": 1e-3})
    t.log_params({"a": 1})
    t.log_metrics({"loss": 0.5}, step=0)
    artifact = tmp_path / "f.txt"
    artifact.write_text("hi")
    t.log_artifact(artifact)
    t.finish()
