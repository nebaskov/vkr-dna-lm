from __future__ import annotations

from pathlib import Path

import pytest
from evaluators.dart_eval.tasks.task5_variant_effect import Task5VariantEffect

_GENOME = {"chr1": "ACGT" * 100}  # 400 bp


def _write_fasta(path: Path, seqs: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for name, seq in seqs.items():
        lines.append(f">{name}")
        lines += [seq[i : i + 60] for i in range(0, len(seq), 60)]
    path.write_text("\n".join(lines) + "\n")


def _tsv(path: Path, header: str, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + "\n".join("\t".join(map(str, r)) for r in rows) + "\n")


def _setup(tmp_path: Path) -> Path:
    refs = tmp_path / "synapse" / "refs"
    _write_fasta(refs / "GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta", _GENOME)
    _write_fasta(refs / "male.hg19.fa", _GENOME)
    idir = tmp_path / "synapse" / "task_5_variant_effect_prediction" / "input_data"
    _tsv(
        idir / "Afr.CaQTLS.tsv",
        "chr_hg38\tpos_hg38\tallele1\tallele2\tlabel\tIsUsed\tin_peaks",
        [
            ("chr1", 100, "A", "G", 1, 1, 1),
            ("chr1", 140, "C", "T", 1, 1, 1),
            ("chr1", 180, "G", "A", 0, 1, 1),
            ("chr1", 220, "C", "G", 0, 1, 1),
            ("chr1", 260, "A", "T", 0, 0, 1),  # dropped: IsUsed=0
        ],
    )
    _tsv(
        idir / "yoruban.dsqtls.benchmarking.tsv",
        "var.chrom\tvar.pos\tvar.allele1\tvar.allele2\tvar.label\tvar.isused",
        [
            ("chr1", 100, "A", "G", 1, 1),
            ("chr1", 140, "C", "T", 1, 1),
            ("chr1", 180, "G", "A", -1, 1),
            ("chr1", 220, "C", "G", -1, 1),
        ],
    )
    return tmp_path


def _tiny_model():
    from models.char import Model

    return Model(n_layer=1, n_head=2, n_embd=16, block_size=64)


def test_task5_scores_variants(tmp_path: Path):
    metrics = Task5VariantEffect(_setup(tmp_path), window=32).evaluate(model=_tiny_model())
    assert set(metrics) == {
        "afr_caqtls/auroc",
        "afr_caqtls/auprc",
        "yoruban_dsqtls/auroc",
        "yoruban_dsqtls/auprc",
    }
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_task5_missing_inputs_raise_filenotfound(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        Task5VariantEffect(tmp_path, window=32).evaluate(model=None)
