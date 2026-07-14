from __future__ import annotations

import shlex
from unittest.mock import patch

from tools.sweep import (
    SECRET_ENVS,
    Cell,
    main,
    render_nebius_command,
)


def test_enumerate_smoke(capsys) -> None:
    rc = main(["enumerate", "target_tokens"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sweep target_tokens: 4 cell(s)" in out
    assert "seed=42" in out


def test_submit_dry_run_does_not_call_nebius(capsys) -> None:
    with patch("tools.sweep.subprocess.run") as mock_run:
        rc = main(["submit", "target_tokens", "--dry-run"])
    assert rc == 0
    mock_run.assert_not_called()
    out = capsys.readouterr().out
    assert "nebius ai job create" in out
    for secret in SECRET_ENVS:
        assert f"--env-secret {secret}={secret}" in out, f"secret {secret} not bound in command"


def test_submit_dry_run_emits_no_secret_values(capsys) -> None:
    with (
        patch.dict(
            "os.environ",
            {
                "MLFLOW_TRACKING_URI": "http://secret-host:5000",
                "AWS_SECRET_ACCESS_KEY": "should-never-appear",
            },
            clear=False,
        ),
        patch("tools.sweep.subprocess.run"),
    ):
        main(["submit", "target_tokens", "--dry-run"])
    out = capsys.readouterr().out
    assert "http://secret-host:5000" not in out
    assert "should-never-appear" not in out


def test_render_nebius_command_shape() -> None:
    cell = Cell(cell_tag="t-1__seed42", seed=42, overrides=("a=1", "seed=42"))
    cmd = render_nebius_command("dna_llm:latest", "target_tokens", cell)
    line = shlex.join(cmd)
    assert "nebius ai job create" in line
    assert "--image dna_llm:latest" in line
    assert "CELL_TAG=t-1__seed42" in line
    assert "ABLATION_NAME=target_tokens" in line
    assert "--platform gpu-h100-sxm" in line
    assert "--args 'train a=1 seed=42'" in line


def test_unknown_manifest_lists_available_in_error(capsys) -> None:
    import pytest

    with pytest.raises(SystemExit) as exc:
        main(["enumerate", "no_such_manifest"])
    msg = str(exc.value)
    assert "sweep manifest not found: no_such_manifest" in msg
    assert "target_tokens" in msg


def test_submit_without_nebius_cli_fails_fast(capsys) -> None:
    import pytest

    with (
        patch("tools.sweep.shutil.which", return_value=None),
        patch("tools.sweep.subprocess.run") as mock_run,
        pytest.raises(SystemExit) as exc,
    ):
        main(["submit", "target_tokens"])
    msg = str(exc.value)
    assert "nebius" in msg.lower()
    mock_run.assert_not_called()


def test_seeds_override_multiplies_cells(capsys) -> None:
    rc = main(["enumerate", "target_tokens", "--seeds", "1,2,3"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "12 cell(s)" in out
    for seed in ("seed=1", "seed=2", "seed=3"):
        assert seed in out
