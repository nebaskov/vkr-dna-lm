from pathlib import Path

from data.chm13.dataset import _index_fasta, _read_bp


def _write_fasta(tmp_path: Path, name: str, seqs: dict[str, str], line_bp: int = 8) -> Path:
    path = tmp_path / f"{name}.fa"
    lines: list[str] = []
    for header, body in seqs.items():
        lines.append(f">{header}")
        for i in range(0, len(body), line_bp):
            lines.append(body[i : i + line_bp])
    path.write_text("\n".join(lines) + "\n")
    return path


def test_index_two_records(tmp_path):
    fa = _write_fasta(tmp_path, "x", {"chr1": "ACGTACGTACGT", "chr2": "AAAACCCC"})
    records = list(_index_fasta(fa))
    assert len(records) == 2
    assert records[0].total_bp == 12
    assert records[1].total_bp == 8


def test_read_bp_offsets_correct(tmp_path):
    body = "ACGTACGTACGTACGTACGT"  # 20 bp
    fa = _write_fasta(tmp_path, "y", {"chr1": body}, line_bp=8)
    rec = next(_index_fasta(fa))
    assert _read_bp(rec, 0, 4, "N") == "ACGT"
    assert _read_bp(rec, 4, 4, "N") == "ACGT"
    # Spanning a line break
    assert _read_bp(rec, 6, 6, "N") == "GTACGT"
    # Past end pads
    assert _read_bp(rec, 18, 4, "N") == "GT" + "NN"


def test_dataset_streaming_indexing(tmp_path):
    from data.chm13 import Dataset

    body = "ACGT" * 32  # 128 bp
    fa = _write_fasta(tmp_path, "z", {"chr1": body}, line_bp=20)
    ds = Dataset(fasta_paths=[fa], seq_length=16, stride=16, pad_short=False)
    ds.load()
    assert len(ds) == 8
    s0 = ds[0]
    assert len(s0) == 16
    assert s0 == body[:16]
    assert ds[7] == body[112:128]


def test_dataset_pad_short(tmp_path):
    from data.chm13 import Dataset

    fa = _write_fasta(tmp_path, "tiny", {"chr1": "ACGT"}, line_bp=8)
    ds = Dataset(fasta_paths=[fa], seq_length=16, stride=16, pad_short=True)
    ds.load()
    assert len(ds) == 1
    s = ds[0]
    assert len(s) == 16
    assert s.startswith("ACGT")
    assert s.endswith("N" * 12)


def test_dataset_index_error(tmp_path):
    from data.chm13 import Dataset

    fa = _write_fasta(tmp_path, "tiny", {"chr1": "ACGTACGTACGT"}, line_bp=8)
    ds = Dataset(fasta_paths=[fa], seq_length=4, stride=4)
    ds.load()
    n = len(ds)
    try:
        ds[n]
    except IndexError:
        return
    raise AssertionError("expected IndexError")
