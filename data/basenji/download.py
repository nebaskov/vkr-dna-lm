"""Download Basenji-style hg38 inputs (FASTA + BED split)."""

from __future__ import annotations

import argparse
import gzip
import shutil
from pathlib import Path

import httpx
from loguru import logger
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

_BUCKET = "https://storage.googleapis.com/basenji_barnyard2"
_FASTA_GZ_URL = f"{_BUCKET}/hg38.ml.fa.gz"
_BED_URL = f"{_BUCKET}/sequences_human.bed"
_FASTA_NAME = "hg38.ml.fa"
_BED_NAME = "sequences_human.bed"
_CHUNK = 1 << 20


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((httpx.HTTPError, OSError)),
    before_sleep=before_sleep_log(logger, "WARNING"),  # type: ignore[arg-type]
)
def _stream_to(url: str, dest: Path) -> None:
    """Stream `url` to `dest` atomically via a *.partial sidecar."""
    partial = dest.with_suffix(dest.suffix + ".partial")
    with httpx.stream("GET", url, timeout=60.0) as resp:
        resp.raise_for_status()
        with partial.open("wb") as fh:
            for chunk in resp.iter_bytes(_CHUNK):
                fh.write(chunk)
    partial.replace(dest)


def _decompress_gz(src: Path, dest: Path) -> None:
    partial = dest.with_suffix(dest.suffix + ".partial")
    with gzip.open(src, "rb") as inp, partial.open("wb") as out:
        shutil.copyfileobj(inp, out)
    partial.replace(dest)


def download(data_dir: str | Path, force: bool = False) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    bed = data_dir / _BED_NAME
    fasta = data_dir / _FASTA_NAME
    fasta_gz = data_dir / (_FASTA_NAME + ".gz")

    if force or not bed.exists():
        logger.info(f"basenji.download | bed → {bed}")
        _stream_to(_BED_URL, bed)
    else:
        logger.info(f"basenji.download | bed already present: {bed}")

    if force or not fasta.exists():
        logger.info(f"basenji.download | fasta.gz → {fasta_gz}")
        _stream_to(_FASTA_GZ_URL, fasta_gz)
        logger.info(f"basenji.download | decompressing → {fasta}")
        _decompress_gz(fasta_gz, fasta)
        fasta_gz.unlink(missing_ok=True)
    else:
        logger.info(f"basenji.download | fasta already present: {fasta}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data-dir",
        default=None,
        help="Where to put the FASTA + BED. Defaults to ${root:data/basenji}.",
    )
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    target = Path(args.data_dir) if args.data_dir else Path("data/basenji")
    download(target, force=args.force)


if __name__ == "__main__":
    main()
