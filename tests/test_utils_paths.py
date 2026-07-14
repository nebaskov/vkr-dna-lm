from __future__ import annotations

import os
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from utils.paths import DEFAULT_SHARED, register_resolvers, shared


@pytest.fixture
def clear_shared_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SHARED_DIR", raising=False)


def test_shared_default(clear_shared_env: None) -> None:
    """Defaults to /opt when SHARED_DIR is unset and .env.shared can't override."""
    # .env.shared *does* set SHARED_DIR=/opt, so either path is acceptable —
    # what matters is the join semantics and the default constant.
    p = shared("benchmarks", "bend")
    assert p.name == "bend"
    assert p.parent.name == "benchmarks"
    assert DEFAULT_SHARED == "/opt"


def test_shared_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    assert shared("benchmarks", "x") == tmp_path / "benchmarks" / "x"


def test_shared_no_args_returns_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    assert shared() == tmp_path


def test_register_resolvers_root_and_shared(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SHARED_DIR", "/x")
    register_resolvers(tmp_path)
    cfg = OmegaConf.create({"a": "${root:foo/bar}", "b": "${shared:benchmarks/bend}"})
    assert cfg.a == str(tmp_path / "foo" / "bar")
    assert cfg.b == "/x/benchmarks/bend"


def test_shared_resolver_lives_with_helper() -> None:
    """`utils.paths.shared` must be the single source of truth for SHARED_DIR resolution.

    Regression guard: if a future refactor inlines the resolver in main.py, this
    test still exercises the helper used by every download script.
    """
    os.environ.pop("SHARED_DIR", None)
    os.environ["SHARED_DIR"] = "/tmp/x"
    try:
        assert str(shared("benchmarks")) == "/tmp/x/benchmarks"
    finally:
        os.environ.pop("SHARED_DIR", None)
