from __future__ import annotations

from pathlib import Path

import pytest
from tools.sweep import SWEEPS_DIR, enumerate_cells

MANIFESTS = sorted(p.stem for p in SWEEPS_DIR.glob("*.yaml"))


def test_sweeps_dir_has_manifests() -> None:
    assert MANIFESTS, "configs/sweeps/ should contain at least one manifest"


@pytest.mark.parametrize("name", MANIFESTS)
def test_manifest_loads_and_cells_unique(name: str) -> None:
    from tools.sweep import _load_manifest

    manifest = _load_manifest(name)
    cells = enumerate_cells(manifest)
    assert cells, f"manifest {name} produced zero cells"
    tags = [c.cell_tag for c in cells]
    assert len(set(tags)) == len(tags), f"duplicate cell_tag in {name}: {tags}"
    for c in cells:
        seed_overrides = [o for o in c.overrides if o.startswith("seed=")]
        assert seed_overrides, f"cell missing seed override: {c}"


def test_target_tokens_cell_count() -> None:
    from tools.sweep import _load_manifest

    cells = enumerate_cells(_load_manifest("target_tokens"))
    assert len(cells) == 4
    targets = sorted(
        int(o.split("=", 1)[1])
        for c in cells
        for o in c.overrides
        if o.startswith("model.tokenizer.target_tokens=")
    )
    assert targets == [256, 512, 1024, 2048]


def test_d_tok_uses_named_presets_not_paired_shell_loop() -> None:
    from tools.sweep import _load_manifest

    cells = enumerate_cells(_load_manifest("d_tok"))
    models = sorted(
        o.split("=", 1)[1] for c in cells for o in c.overrides if o.startswith("model=")
    )
    assert models == ["recursive", "recursive_large", "recursive_small"]
    for c in cells:
        assert not any("d_backbone" in o for o in c.overrides), (
            "d_tok sweep should pair via named presets, not raw d_backbone overrides"
        )


def test_rc_context_cross_product() -> None:
    from tools.sweep import _load_manifest

    cells = enumerate_cells(_load_manifest("rc_context"))
    assert len(cells) == 2 * 4


def test_cell_tag_format_drops_manifest_prefix() -> None:
    from tools.sweep import _load_manifest

    cells = enumerate_cells(_load_manifest("target_tokens"))
    expected = {
        "target_tokens-256__seed42",
        "target_tokens-512__seed42",
        "target_tokens-1024__seed42",
        "target_tokens-2048__seed42",
    }
    assert {c.cell_tag for c in cells} == expected


def test_repo_has_no_stale_d_tok_experiment_yaml() -> None:
    legacy = Path(__file__).resolve().parent.parent / "configs/experiment/ablation_d_tok.yaml"
    assert not legacy.exists(), (
        "ablation_d_tok.yaml is replaced by configs/sweeps/d_tok.yaml + named presets"
    )
