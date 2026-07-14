from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest
from evaluators.dart_eval.tasks.task1_motif_discovery import Task1MotifDiscovery, dinuc_shuffle


def _dinucs(s: str) -> Counter[str]:
    return Counter(s[i : i + 2] for i in range(len(s) - 1))


def test_dinuc_shuffle_preserves_composition():
    seq = "ACGTACGTACGTGGCCAATTACACACGTGTGT"
    out = dinuc_shuffle(seq, random.Random(0))
    assert len(out) == len(seq)
    assert Counter(out) == Counter(seq)
    assert _dinucs(out) == _dinucs(seq)
    assert out[0] == seq[0]


def test_dinuc_shuffle_short_passthrough():
    assert dinuc_shuffle("AC", random.Random(0)) == "AC"
    assert dinuc_shuffle("", random.Random(0)) == ""


def _write_fasta(path: Path, seqs: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for name, seq in seqs.items():
        lines.append(f">{name}")
        lines += [seq[i : i + 60] for i in range(0, len(seq), 60)]
    path.write_text("\n".join(lines) + "\n")


def _setup(tmp_path: Path) -> Path:
    syn = tmp_path / "synapse"
    _write_fasta(
        syn / "refs" / "GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta",
        {"chr1": "ACGTGGCCAATT" * 120},  # 1440 bp
    )
    bed = syn / "task_1_ccre" / "input_data" / "ENCFF420VPZ.bed"
    bed.parent.mkdir(parents=True, exist_ok=True)
    bed.write_text(
        "chr1\t100\t250\tcCRE-1\t.\t.\tPLS\n"
        "chr1\t400\t520\tcCRE-2\t.\t.\tELS\n"
        "chr1\t700\t900\tcCRE-3\t.\t.\tCTCF\n"
        "chrZ\t10\t50\tnope\t.\t.\tX\n"  # unknown chrom -> skipped
    )
    return tmp_path


def _tiny_model():
    from models.char import Model

    return Model(n_layer=1, n_head=2, n_embd=16, block_size=128)


def test_task1_scores_ccres(tmp_path: Path):
    metrics = Task1MotifDiscovery(_setup(tmp_path), window=64).evaluate(model=_tiny_model())
    assert set(metrics) == {"accuracy", "mean_logratio"}
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert isinstance(metrics["mean_logratio"], float)


def test_task1_missing_inputs_raise(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        Task1MotifDiscovery(tmp_path, window=64).evaluate(model=None)
