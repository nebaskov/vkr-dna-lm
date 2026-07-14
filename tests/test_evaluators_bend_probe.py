from __future__ import annotations

from pathlib import Path

import pytest
from evaluators.bend.tasks.base import _multi_hot
from evaluators.bend.tasks.chromatin_accessibility import ChromatinAccessibility
from evaluators.bend.tasks.splice_site import SpliceSite


def test_multi_hot():
    assert _multi_hot([0, 2], 4) == [1, 0, 1, 0]
    assert _multi_hot([], 3) == [0, 0, 0]
    assert _multi_hot([5, -1], 3) == [0, 0, 0]  # out-of-range ignored


def _write_fasta(path: Path, seqs: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for name, seq in seqs.items():
        lines.append(f">{name}")
        lines += [seq[i : i + 60] for i in range(0, len(seq), 60)]
    path.write_text("\n".join(lines) + "\n")


_BED = """chromosome\tstart\tend\tscore\t-\tstrand\tlabel\tsplit
1\t100\t164\t.\t1\t+\t0\ttrain
1\t300\t364\t.\t1\t+\t1\ttrain
1\t500\t564\t.\t1\t+\t0,1\ttrain
1\t700\t764\t.\t1\t+\t1\ttest
1\t900\t964\t.\t1\t+\t0\ttest
1\t1100\t1164\t.\t1\t+\t0,1\ttest
zz\t10\t74\t.\t1\t+\t0\ttest
"""


def _setup(tmp_path: Path) -> Path:
    _write_fasta(tmp_path / "data" / "genomes" / "GRCh37.no-chr.fa", {"1": "ACGTGGCCAATT" * 200})
    bed = tmp_path / "data" / "chromatin_accessibility" / "chromatin_accessibility.bed"
    bed.parent.mkdir(parents=True, exist_ok=True)
    bed.write_text(_BED)
    return tmp_path


def _tiny_model():
    from models.char import Model

    return Model(n_layer=1, n_head=2, n_embd=16, block_size=128)


def test_bend_probe_scores(tmp_path: Path):
    task = ChromatinAccessibility(_setup(tmp_path), n_labels=2)
    metrics = task.evaluate(model=_tiny_model())
    assert set(metrics) == {"auroc_macro"}
    assert 0.0 <= metrics["auroc_macro"] <= 1.0


def test_bend_probe_missing_data_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ChromatinAccessibility(tmp_path, n_labels=2).evaluate(model=None)


def test_bend_probe_chr_prefix_toggle(tmp_path: Path):
    # Histone/CpG ship `chr1` BEDs against the bare-chrom FASTA — the loader must
    # toggle the prefix or every row gets skipped (the original `loaded train=0` bug).
    _write_fasta(tmp_path / "data" / "genomes" / "GRCh37.no-chr.fa", {"1": "ACGTGGCCAATT" * 200})
    bed = tmp_path / "data" / "chromatin_accessibility" / "chromatin_accessibility.bed"
    bed.parent.mkdir(parents=True, exist_ok=True)
    bed.write_text(_BED.replace("1\t", "chr1\t"))  # flip to chr-prefixed chroms
    metrics = ChromatinAccessibility(tmp_path, n_labels=2).evaluate(model=_tiny_model())
    assert 0.0 <= metrics["auroc_macro"] <= 1.0


def test_bend_stub_task_raises(tmp_path: Path):
    # splice_site stays a scaffold — no splice-site data on the BEND ERDA share.
    with pytest.raises(NotImplementedError):
        SpliceSite(tmp_path).evaluate(model=None)


_VARIANT_BED = """chromosome\tpos\tref\talt\tlabel
chr1\t100\tA\tG\t1
chr1\t200\tC\tT\t1
chr1\t300\tG\tA\t0
chr1\t400\tT\tC\t0
"""


def _setup_variant(tmp_path: Path) -> Path:
    _write_fasta(
        tmp_path / "data" / "genomes" / "GRCh38.primary_assembly.genome.fa",
        {"chr1": "ACGTGGCCAATT" * 80},  # 960 bp
    )
    vdir = tmp_path / "data" / "variant_effects"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "variant_effects_disease.bed").write_text(_VARIANT_BED)
    (vdir / "variant_effects_expression.bed").write_text(_VARIANT_BED)
    return tmp_path


def test_bend_variant_effect_scores(tmp_path: Path):
    from evaluators.bend.tasks.variant_effect import VariantEffect

    task = VariantEffect(_setup_variant(tmp_path), window=32)
    metrics = task.evaluate(model=_tiny_model())
    assert set(metrics) == {"disease/auroc", "expression/auroc"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_bend_variant_effect_missing_data_raises(tmp_path: Path):
    from evaluators.bend.tasks.variant_effect import VariantEffect

    with pytest.raises(FileNotFoundError):
        VariantEffect(tmp_path, window=32).evaluate(model=None)


def test_bend_variant_effect_bad_header_raises(tmp_path: Path):
    from evaluators.bend.tasks.variant_effect import VariantEffect

    _write_fasta(
        tmp_path / "data" / "genomes" / "GRCh38.primary_assembly.genome.fa",
        {"chr1": "ACGT" * 100},
    )
    vdir = tmp_path / "data" / "variant_effects"
    vdir.mkdir(parents=True, exist_ok=True)
    # missing `ref`/`alt` columns
    (vdir / "variant_effects_disease.bed").write_text("chromosome\tpos\tlabel\nchr1\t100\t1\n")
    (vdir / "variant_effects_expression.bed").write_text("chromosome\tpos\tlabel\nchr1\t100\t1\n")
    with pytest.raises(RuntimeError, match="column for `ref`"):
        VariantEffect(tmp_path, window=32).evaluate(model=_tiny_model())
