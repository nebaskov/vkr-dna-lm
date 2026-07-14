from __future__ import annotations

from pathlib import Path

import pytest
from evaluators.dart_eval.tasks.task2_footprinting import (
    Task2Footprinting,
    _insert_motif,
    read_meme_consensus,
)

_MEME_TEXT = """MEME version 4

ALPHABET= ACGT

strands: + -

Background letter frequencies
A 0.25 C 0.25 G 0.25 T 0.25

MOTIF M1.test
letter-probability matrix: alength= 4 w= 4 nsites= 10
0.90 0.05 0.03 0.02
0.02 0.90 0.05 0.03
0.03 0.02 0.90 0.05
0.05 0.03 0.02 0.90
URL https://example.com/M1

MOTIF M2.test
letter-probability matrix: alength= 4 w= 3 nsites= 10
0.01 0.01 0.97 0.01
0.97 0.01 0.01 0.01
0.01 0.97 0.01 0.01
"""


def test_read_meme_consensus(tmp_path: Path):
    meme = tmp_path / "x.meme"
    meme.write_text(_MEME_TEXT)
    assert read_meme_consensus(meme) == {"M1.test": "ACGT", "M2.test": "GAC"}


def test_insert_motif_centered():
    assert _insert_motif("AAAAAAAA", "CG") == "AAACGAAA"
    assert _insert_motif("AAAAAA", "T") == "AAATAA"


def _write_fasta(path: Path, seqs: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for name, seq in seqs.items():
        lines.append(f">{name}")
        lines += [seq[i : i + 60] for i in range(0, len(seq), 60)]
    path.write_text("\n".join(lines) + "\n")


def _setup(tmp_path: Path) -> Path:
    syn = tmp_path / "synapse"
    (syn / "task_2_footprinting" / "input_data").mkdir(parents=True, exist_ok=True)
    (syn / "task_2_footprinting" / "input_data" / "H12CORE_meme_format.meme").write_text(_MEME_TEXT)
    _write_fasta(
        syn / "refs" / "GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta",
        {"chr1": "ACGTGGCCAATT" * 200},  # 2400 bp
    )
    return tmp_path


def _tiny_model():
    from models.char import Model

    return Model(n_layer=1, n_head=2, n_embd=16, block_size=128)


def test_task2_footprinting(tmp_path: Path):
    task = Task2Footprinting(_setup(tmp_path), n_backgrounds=3, max_samples=2, window=64, seed=0)
    metrics = task.evaluate(model=_tiny_model())
    assert set(metrics) == {"footprint_accuracy", "mean_logratio"}
    assert 0.0 <= metrics["footprint_accuracy"] <= 1.0
    assert isinstance(metrics["mean_logratio"], float)


def test_task2_missing_inputs_raise(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        Task2Footprinting(tmp_path, window=64).evaluate(model=None)
