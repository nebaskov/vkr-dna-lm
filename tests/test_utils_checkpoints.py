from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from omegaconf import OmegaConf
from utils.checkpoints import assert_compatible, load_into, resolve_checkpoint


def _make_run(runs_dir: Path, run_id: str, files: list[str]) -> Path:
    ckpt_dir = runs_dir / run_id / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    for name in files:
        (ckpt_dir / name).write_bytes(b"")
    return ckpt_dir


def test_resolve_explicit_path(tmp_path):
    f = tmp_path / "x.pt"
    f.write_bytes(b"")
    out = resolve_checkpoint(str(f), "char", runs_dir=tmp_path)
    assert out == f


def test_resolve_explicit_run_dir(tmp_path):
    runs = tmp_path / "runs"
    _make_run(runs, "2026-05-10_01-00_char", ["best.pt", "final.pt"])
    out = resolve_checkpoint(str(runs / "2026-05-10_01-00_char"), "char", runs_dir=runs)
    assert out.name == "best.pt"


def test_resolve_run_id(tmp_path):
    runs = tmp_path / "runs"
    _make_run(runs, "2026-05-10_01-00_char", ["best.pt"])
    out = resolve_checkpoint("2026-05-10_01-00_char", "char", runs_dir=runs)
    assert out.name == "best.pt"


def test_resolve_auto_picks_latest(tmp_path):
    runs = tmp_path / "runs"
    _make_run(runs, "2026-05-10_01-00_char", ["final.pt"])
    _make_run(runs, "2026-05-10_02-00_char", ["best.pt"])
    out = resolve_checkpoint(None, "char", runs_dir=runs)
    assert out.parent.parent.name == "2026-05-10_02-00_char"
    assert out.name == "best.pt"


def test_resolve_auto_falls_back_to_final(tmp_path):
    runs = tmp_path / "runs"
    _make_run(runs, "2026-05-10_01-00_char", ["final.pt"])
    out = resolve_checkpoint(None, "char", runs_dir=runs)
    assert out.name == "final.pt"


def test_resolve_filters_by_model_name(tmp_path):
    runs = tmp_path / "runs"
    _make_run(runs, "2026-05-10_01-00_char", ["best.pt"])
    _make_run(runs, "2026-05-10_02-00_bpe", ["best.pt"])
    out = resolve_checkpoint(None, "bpe", runs_dir=runs)
    assert "_bpe" in out.parent.parent.name


def test_resolve_no_runs_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(None, "char", runs_dir=tmp_path / "nonexistent")


def test_resolve_no_match_raises(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        resolve_checkpoint(None, "bpe", runs_dir=runs)


def test_assert_compatible_target_match():
    cfg = OmegaConf.create({"model": {"_target_": "models.char.Model", "n_layer": 4}})
    train = {"model": {"_target_": "models.char.Model", "n_layer": 4}}
    assert_compatible(cfg, train)  # no raise


def test_assert_compatible_target_mismatch_raises():
    cfg = OmegaConf.create({"model": {"_target_": "models.char.Model"}})
    train = {"model": {"_target_": "models.bpe.Model"}}
    with pytest.raises(RuntimeError, match="model class mismatch"):
        assert_compatible(cfg, train)


def test_assert_compatible_arch_mismatch_raises():
    cfg = OmegaConf.create({"model": {"_target_": "models.char.Model", "n_layer": 12}})
    train = {"model": {"_target_": "models.char.Model", "n_layer": 6}}
    with pytest.raises(RuntimeError, match="architecture differs"):
        assert_compatible(cfg, train)


def test_assert_compatible_missing_train_cfg_warns():
    cfg = OmegaConf.create({"model": {"_target_": "models.char.Model"}})
    assert_compatible(cfg, None)  # logs warning, no raise


def test_load_into_calls_state_dict(tmp_path):
    p = tmp_path / "x.pt"
    torch.save({"model": {"weight": torch.zeros(3)}, "iter_num": 100}, p)
    fake_model = MagicMock()
    fake_model.parameters.return_value = iter([torch.zeros(1)])
    state = load_into(fake_model, p)
    fake_model.load_state_dict.assert_called_once()
    assert state["iter_num"] == 100
