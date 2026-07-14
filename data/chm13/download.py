from __future__ import annotations

import argparse
import gzip
import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import IO, Any, cast

import httpx
from loguru import logger
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

URL = (
    "https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/"
    "assemblies/analysis_set/chm13v2.0_noY.fa.gz"
)
FILENAME = "chm13v2.0_noY.fa"
CHUNK = 1 << 20  # 1 MiB
EXPECTED_SHA256: str | None = None


class _HttpReader:
    """File-like adapter over `httpx.Response.iter_bytes` for `gzip.GzipFile`.

    Tees every byte through a SHA256 hasher so we can verify the compressed
    payload integrity without an extra disk pass.
    """

    def __init__(self, resp: httpx.Response, hasher: Any) -> None:
        self._it = resp.iter_bytes(CHUNK)
        self._hasher = hasher
        self._buf = b""

    def read(self, n: int = -1) -> bytes:
        while n < 0 or len(self._buf) < n:
            try:
                chunk = next(self._it)
            except StopIteration:
                break
            self._hasher.update(chunk)
            self._buf += chunk
        if n < 0:
            out, self._buf = self._buf, b""
            return out
        out, self._buf = self._buf[:n], self._buf[n:]
        return out


# CPU fallback: file I/O over the network and gzip decompression — no GPU equivalent.
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((httpx.HTTPError, OSError)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _stream_download_and_unzip(url: str, dst: Path) -> None:
    """Stream `url` through gzip into `dst` atomically.

    The .gz never lands on disk; HTTP body bytes flow:
    `httpx → SHA256 hasher → gzip decoder → dst.partial → os.replace(dst)`.
    Saves the compressed-size disk write + re-read versus the two-phase
    download-then-decompress flow.
    """
    partial = dst.with_suffix(dst.suffix + ".partial")
    sha = hashlib.sha256()
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        reader = _HttpReader(resp, sha)
        with (
            gzip.GzipFile(fileobj=cast(IO[bytes], reader), mode="rb") as gz,
            partial.open("wb") as out,
        ):
            shutil.copyfileobj(gz, out, length=CHUNK)
    if EXPECTED_SHA256 and sha.hexdigest() != EXPECTED_SHA256:
        partial.unlink(missing_ok=True)
        raise OSError(f"sha256 mismatch for {url}: got {sha.hexdigest()}")
    os.replace(partial, dst)


def download(data_dir: str | Path = "outputs/data/chm13", force: bool = False) -> Path:
    """Download + decompress CHM13 v2.0 (no Y) into `data_dir`. Idempotent unless `force`."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    fasta = data_dir / FILENAME
    if fasta.exists() and fasta.stat().st_size > 0 and not force:
        logger.info(f"CHM13 already at {fasta}; skip")
        return fasta
    if force and fasta.exists():
        logger.info(f"force=True; removing {fasta}")
        fasta.unlink()
    logger.info(f"streaming + unzipping CHM13 v2.0 (no Y) → {fasta}")
    _stream_download_and_unzip(URL, fasta)
    return fasta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="redownload even if cached")
    args = parser.parse_args()
    download(force=args.force)
