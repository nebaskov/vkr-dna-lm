import gzip
import io
from unittest.mock import patch

import pytest
from data.chm13 import download as download_module


def _gzip_bytes(data: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as fh:
        fh.write(data)
    return buf.getvalue()


class _FakeResp:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def raise_for_status(self) -> None:
        pass

    def iter_bytes(self, _: int):
        yield from self._chunks

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *a: object) -> None:
        pass


def test_download_skips_when_present(tmp_path):
    fasta = tmp_path / download_module.FILENAME
    fasta.write_text("dummy")
    out = download_module.download(tmp_path)
    assert out == fasta


def test_download_streams_and_unzips_in_one_pass(tmp_path):
    body = b"ACGT" * 16
    gz = _gzip_bytes(body)
    with patch("data.chm13.download.httpx.stream", return_value=_FakeResp([gz])):
        out = download_module.download(tmp_path)
    assert out.read_bytes() == body
    # No intermediate .gz must exist on disk.
    assert not (tmp_path / f"{download_module.FILENAME}.gz").exists()
    assert not list(tmp_path.glob("*.partial"))


def test_stream_download_chunked(tmp_path):
    body = b"x" * 4096
    gz = _gzip_bytes(body)
    chunks = [gz[i : i + 256] for i in range(0, len(gz), 256)]
    with patch("data.chm13.download.httpx.stream", return_value=_FakeResp(chunks)):
        dst = tmp_path / "out.fa"
        download_module._stream_download_and_unzip("https://x/y", dst)
    assert dst.read_bytes() == body
    assert not (tmp_path / "out.fa.partial").exists()


def test_stream_download_sha_mismatch_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(download_module, "EXPECTED_SHA256", "deadbeef" * 8)
    gz = _gzip_bytes(b"abc")
    with (
        patch("data.chm13.download.httpx.stream", return_value=_FakeResp([gz])),
        pytest.raises(OSError, match="sha256"),
    ):
        download_module._stream_download_and_unzip("https://x/y", tmp_path / "f.bin")
    assert not (tmp_path / "f.bin").exists()
    assert not (tmp_path / "f.bin.partial").exists()


def test_http_reader_returns_empty_when_exhausted(tmp_path):
    import hashlib

    h = hashlib.sha256()
    reader = download_module._HttpReader(_FakeResp([b"abc"]), h)
    assert reader.read(2) == b"ab"
    assert reader.read(10) == b"c"
    assert reader.read(1) == b""
    assert h.hexdigest() == hashlib.sha256(b"abc").hexdigest()
