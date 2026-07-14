from pathlib import Path

from data.chm13 import Dataset


def sample_path() -> str:
    return str(Path(__file__).resolve().parent / "test_data" / "sample.fa")


def test_loads_and_chunks_with_padding():
    ds = Dataset(fasta_paths=[sample_path()], seq_length=512, stride=256, pad_short=True)
    ds.load()
    samples = list(ds.stream_samples())
    assert len(samples) > 0
    assert all(len(s) == 512 for s in samples)


def test_streaming_no_padding_skips_short():
    ds = Dataset(fasta_paths=[sample_path()], seq_length=512, stride=256, pad_short=False)
    ds.load()
    samples = list(ds.stream_samples())
    assert all(len(s) == 512 for s in samples)
    assert len(samples) >= 1


def test_indexing_consistent_with_streaming():
    ds = Dataset(fasta_paths=[sample_path()], seq_length=64, stride=64, pad_short=False)
    ds.load()
    streamed = list(ds.stream_samples())
    indexed = [ds[i] for i in range(len(ds))]
    assert streamed == indexed


def test_indexing_raises_when_not_loaded():
    ds = Dataset(fasta_paths=[sample_path()], seq_length=64)
    try:
        ds[0]
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError before load()")
