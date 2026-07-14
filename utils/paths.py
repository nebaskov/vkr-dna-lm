"""Path helpers + OmegaConf resolvers for `${root:...}` and `${shared:...}`.

`${root:<sub>}` resolves to `<repo>/<sub>` — used for per-user, in-repo paths
(run outputs, MLflow store, local data caches).

`${shared:<sub>}` resolves to `${SHARED_DIR:-/opt}/<sub>` — used for cross-user,
host-wide assets on a shared VM (e.g. benchmark source data at
`/opt/benchmarks/`). Eval *outputs* still go under `outputs/runs/` per
AGENTS.md §6; only inputs that are identical for every user belong here.
"""

from __future__ import annotations

import os
from pathlib import Path

from omegaconf import OmegaConf

from utils.env import load_env

DEFAULT_SHARED = "/opt"


def shared(*parts: str) -> Path:
    """Return a path under the cross-user shared root.

    Args:
        parts: path components joined onto the shared root.
    """
    load_env()
    return Path(os.environ.get("SHARED_DIR", DEFAULT_SHARED)).joinpath(*parts)


def register_resolvers(root: Path) -> None:
    """Register `${root:...}` and `${shared:...}` OmegaConf resolvers."""
    OmegaConf.register_new_resolver("root", lambda *p: str(root.joinpath(*p)), replace=True)
    OmegaConf.register_new_resolver("shared", lambda *p: str(shared(*p)), replace=True)
