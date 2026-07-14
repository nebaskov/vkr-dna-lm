"""Smoke tests for the configs/experiment/ ablation baseline yamls.

Each preset must compose cleanly with the base config. Sweep axes are
declared in configs/sweeps/<name>.yaml and exercised by
tests/test_sweep_manifest.py — this file no longer asserts sweeper.params.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from utils.paths import register_resolvers

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = str(REPO_ROOT / "configs")

# Install the real ${root:...} / ${shared:...} resolvers exactly once so
# hydra.compose can resolve them; safer than mocking them globally
# per-test (which leaks across the pytest session).
register_resolvers(REPO_ROOT)


def _compose(name: str) -> OmegaConf:
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        return compose(
            config_name="config",
            overrides=[f"+experiment={name}"],
            return_hydra_config=True,
        )


def test_ablation_target_tokens_compose() -> None:
    cfg = _compose("ablation_target_tokens")
    assert cfg.model._target_ == "models.recursive.Model"
    assert cfg.data._target_ == "data.chm13.Dataset"
    assert cfg.mode == "train"
    assert cfg.model.max_len == 2048
    assert cfg.trainer.max_iters == 15000


def test_ablation_max_merge_ratio_compose() -> None:
    cfg = _compose("ablation_max_merge_ratio")
    assert cfg.model._target_ == "models.recursive.Model"
    assert cfg.trainer.max_iters == 15000


def test_ablation_masking_compose() -> None:
    cfg = _compose("ablation_masking")
    assert cfg.collator.mask_prob == pytest.approx(0.15)
    assert cfg.trainer.max_iters == 15000


def test_ablation_rc_context_compose() -> None:
    cfg = _compose("ablation_rc_context")
    assert cfg.collator.rc_aug_prob == pytest.approx(0.0)
    # Compression OFF: data.seq_length == target_tokens == max_len so the
    # recursive tokenizer's _num_levels short-circuits to 0 (see docstring).
    assert cfg.model.tokenizer.max_len == cfg.model.max_len
    assert cfg.model.tokenizer.target_tokens == cfg.model.max_len
    assert cfg.data.seq_length == cfg.model.max_len
    assert cfg.trainer.max_iters == 15000


def test_ablation_gate_temperature_compose() -> None:
    cfg = _compose("ablation_gate_temperature")
    assert cfg.model._target_ == "models.recursive.Model"
    # Default (un-swept) value matches the model config.
    assert cfg.model.tokenizer.gate_temperature == pytest.approx(1.0)
    assert cfg.trainer.max_iters == 15000


def test_ablation_aux_loss_weight_compose() -> None:
    cfg = _compose("ablation_aux_loss_weight")
    assert cfg.model._target_ == "models.recursive.Model"
    # Default reflects REVISION's "may stay at 0" claim; sweep adds 0.5 / 1.0.
    assert cfg.trainer.aux_loss_weight == pytest.approx(0.0)
    assert cfg.trainer.max_iters == 15000


def test_ablation_window_size_compose() -> None:
    cfg = _compose("ablation_window_size")
    assert cfg.model._target_ == "models.recursive.Model"
    assert cfg.model.tokenizer.window_size == 1024
    assert cfg.trainer.max_iters == 15000


def test_no_sweeper_params_in_experiment_baselines() -> None:
    """Sweeper params moved to configs/sweeps/; experiment files are now
    single-trial baselines consumed via `+experiment=...`.

    Hydra's BasicSweeper always advertises a `params` key (defaulting to
    None), so we assert the value is unset rather than the key is absent.
    """
    for name in (
        "ablation_target_tokens",
        "ablation_max_merge_ratio",
        "ablation_masking",
        "ablation_rc_context",
        "ablation_gate_temperature",
        "ablation_aux_loss_weight",
        "ablation_window_size",
    ):
        cfg = _compose(name)
        sweeper_params = cfg.hydra.sweeper.get("params")
        assert sweeper_params is None, (
            f"{name} still ships hydra.sweeper.params={sweeper_params}; move to configs/sweeps/"
        )


def test_collator_overrides_threaded_to_model_collator() -> None:
    """`cfg.collator` propagates through main.py's
    `model.collator(**collator_kwargs)` pass-through."""
    from hydra.utils import instantiate

    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name="config",
            overrides=[
                "+experiment=ablation_masking",
                "model=char",
                "model.n_layer=1",
                "model.n_head=2",
                "model.n_embd=16",
                "model.block_size=32",
                "collator.mask_prob=0.30",
            ],
        )
    model = instantiate(cfg.model)
    kwargs = OmegaConf.to_container(cfg.collator, resolve=True)
    coll = model.collator(**kwargs)  # type: ignore[arg-type]
    assert coll.mask_prob == pytest.approx(0.30)


def test_collator_rc_aug_flag_stored() -> None:
    """The MLMCollator stores `rc_aug_prob` and exposes the RC helper."""
    from models.char import Model
    from trainers.vanilla.collator import _reverse_complement

    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=32)
    coll = model.collator(rc_aug_prob=0.5)
    assert coll.rc_aug_prob == pytest.approx(0.5)
    assert _reverse_complement("ACGT") == "ACGT"
    assert _reverse_complement("AAAA") == "TTTT"
    assert _reverse_complement("ACGTN") == "NACGT"
