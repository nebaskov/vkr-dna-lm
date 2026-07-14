"""Host-side sweep orchestrator.

Reads a manifest from `configs/sweeps/<name>.yaml`, enumerates cells
(cartesian product of axes x seeds), and either prints the plan
(`enumerate`) or submits one Nebius Job per cell (`submit`). The
training container stays single-trial.

Secrets (MLflow tracking URL, S3 creds) are bound by name via Nebius's
secret service; this script never sees the values.
"""

from __future__ import annotations

import argparse
import itertools
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SWEEPS_DIR = REPO_ROOT / "configs" / "sweeps"

# Nebius secret bindings: values land in env at job start; never quoted here.
SECRET_ENVS: tuple[str, ...] = (
    "MLFLOW_TRACKING_URI",
    "MLFLOW_ARTIFACT_ROOT",
    "MLFLOW_S3_ENDPOINT_URL",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
)


@dataclass(frozen=True)
class Cell:
    cell_tag: str
    seed: int
    overrides: tuple[str, ...]


def _slug(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")


def _axis_short(key: str) -> str:
    return key.rsplit(".", 1)[-1]


def _available_manifests() -> list[str]:
    return sorted(p.stem for p in SWEEPS_DIR.glob("*.yaml"))


def _load_manifest(name: str) -> dict[str, Any]:
    path = SWEEPS_DIR / f"{name}.yaml"
    if not path.exists():
        avail = ", ".join(_available_manifests()) or "(none)"
        raise SystemExit(f"sweep manifest not found: {name}. available: {avail}")
    with path.open() as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise SystemExit(f"manifest must be a mapping: {path}")
    return cast(dict[str, Any], data)


def enumerate_cells(manifest: dict[str, Any], seed_override: list[int] | None = None) -> list[Cell]:
    name = str(manifest["name"])
    base: list[str] = [str(s) for s in manifest.get("base_overrides") or []]
    raw_axes = manifest.get("axes") or {}
    axes: dict[str, list[Any]] = {str(k): list(v) for k, v in raw_axes.items()}
    seeds: list[int] = seed_override or [int(s) for s in manifest.get("seeds") or [42]]

    axis_keys = list(axes.keys())
    combos: list[tuple[Any, ...]] = (
        list(itertools.product(*(axes[k] for k in axis_keys))) if axis_keys else [()]
    )

    cells: list[Cell] = []
    for seed in seeds:
        for combo in combos:
            axis_parts = [
                f"{_axis_short(k)}-{_slug(v)}" for k, v in zip(axis_keys, combo, strict=True)
            ]
            cell_tag = (
                "__".join([*axis_parts, f"seed{seed}"]) if axis_parts else f"{name}__seed{seed}"
            )
            overrides = tuple(
                [
                    *base,
                    *(f"{k}={v}" for k, v in zip(axis_keys, combo, strict=True)),
                    f"seed={seed}",
                ]
            )
            cells.append(Cell(cell_tag=cell_tag, seed=seed, overrides=overrides))

    # Extra cells live outside the cartesian product — used when one ablation
    # cell can't be expressed as a single axis value (e.g. a boolean alternative
    # that swaps the whole code path). Each entry: {tag, overrides: [...]}.
    for extra in manifest.get("extra_cells") or []:
        tag = str(extra["tag"])
        extra_overrides: list[str] = [str(o) for o in extra.get("overrides", [])]
        seed_from_override = next(
            (int(o.split("=", 1)[1]) for o in extra_overrides if o.startswith("seed=")),
            seeds[0] if seeds else 42,
        )
        cells.append(
            Cell(cell_tag=tag, seed=seed_from_override, overrides=tuple([*base, *extra_overrides]))
        )
    return cells


def render_nebius_command(
    image: str,
    ablation: str,
    cell: Cell,
    platform: str = "gpu-h100-sxm",
    preset: str = "1gpu-16vcpu-200gb",
    s3_volume: str | None = "s3://glm:/mnt/glm:ro",
) -> list[str]:
    """Produce argv for one Nebius AI Job creation.

    Uses `nebius ai job create` (the only job-creation subcommand; the
    older `nebius compute job submit` referenced in earlier docs does
    not exist). Secret env bindings use `--env-secret KEY=SECRET_NAME`
    so values never appear here.
    """
    args = " ".join(["train", *cell.overrides])
    cmd: list[str] = [
        "nebius",
        "ai",
        "job",
        "create",
        "--name",
        f"dna-llm-{cell.cell_tag}",
        "--image",
        image,
        "--platform",
        platform,
        "--preset",
        preset,
        "--env",
        f"CELL_TAG={cell.cell_tag}",
        "--env",
        f"ABLATION_NAME={ablation}",
    ]
    if s3_volume is not None:
        cmd.extend(["--volume", s3_volume])
    for secret in SECRET_ENVS:
        cmd.extend(["--env-secret", f"{secret}={secret}"])
    cmd.extend(["--args", args])
    return cmd


def _print_plan(name: str, cells: list[Cell]) -> None:
    print(f"sweep {name}: {len(cells)} cell(s)")
    for c in cells:
        joined = " ".join(c.overrides)
        print(f"  {c.cell_tag}   seed={c.seed}   overrides: {joined}")


def _parse_seed_override(arg: str | None) -> list[int] | None:
    if not arg:
        return None
    return [int(s) for s in arg.split(",") if s.strip()]


def cmd_enumerate(args: argparse.Namespace) -> int:
    cells = enumerate_cells(_load_manifest(str(args.name)), _parse_seed_override(args.seeds))
    _print_plan(str(args.name), cells)
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    manifest = _load_manifest(str(args.name))
    cells = enumerate_cells(manifest, _parse_seed_override(args.seeds))
    _print_plan(str(args.name), cells)
    if not args.dry_run and shutil.which("nebius") is None:
        raise SystemExit(
            "`nebius` CLI not on PATH. Install it or re-run with --dry-run to see the planned commands."
        )
    for cell in cells:
        cmd = render_nebius_command(str(args.image), str(args.name), cell)
        print("\n$ " + shlex.join(cmd))
        if args.dry_run:
            continue
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            raise SystemExit(f"submission failed for cell {cell.cell_tag}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="dna_llm sweep orchestrator")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("enumerate", help="print the cell plan and exit")
    pe.add_argument("name")
    pe.add_argument("--seeds", help="override manifest seeds with comma-separated ints")
    pe.set_defaults(func=cmd_enumerate)

    ps = sub.add_parser("submit", help="submit one Nebius Job per cell")
    ps.add_argument("name")
    ps.add_argument("--image", default="dna_llm:latest")
    ps.add_argument("--dry-run", action="store_true")
    ps.add_argument("--seeds", help="override manifest seeds with comma-separated ints")
    ps.set_defaults(func=cmd_submit)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
