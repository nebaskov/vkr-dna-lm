from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urljoin

import httpx
from loguru import logger
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from utils.paths import shared

REPO = "https://github.com/frederikkemarin/BEND.git"

# marin2024bend -- BEND benchmark public data share on ERDA; same share id used
# by the upstream `scripts/download_bend.py`, mirrored with its directory layout.
ERDA_BASE = "https://sid.erda.dk/"
ERDA_SHARE_ID = "f6hdp1zTzh"

# Top-level directories on the share that hold the baseline models BEND trained
# (ConvNet / AWD-LSTM / ResNet-LM checkpoints) — not needed to evaluate our own
# model; skipped unless `full=True`.
SKIP_TOP_DIRS = frozenset({"pretrained_models"})
# Per-embedder precomputed-embedding bundles, if present on the share.
SKIP_FILE_SUFFIXES = (".tar.gz",)
CHUNK = 1 << 20  # 1 MiB

_FILE_RE = re.compile(r'href="(/share_redirect/[^"]+)"')
_DIR_RE = re.compile(r'directoryicon[^>]*current_dir=([^&"]+)')

_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((httpx.HTTPError, OSError)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)


def _clone_repo(data_dir: Path, force: bool) -> Path:
    repo_dir = data_dir / "repo"
    if repo_dir.exists() and not force:
        logger.info(f"BEND repo already at {repo_dir}; skip")
        return repo_dir
    if force and repo_dir.exists():
        logger.info(f"force=True; removing {repo_dir}")
        subprocess.run(["rm", "-rf", str(repo_dir)], check=True)
    logger.info(f"cloning BEND → {repo_dir}")
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(repo_dir)], check=True)
    return repo_dir


def _listing_url(current_dir: str) -> str:
    return f"{ERDA_BASE}cgi-sid/ls.py?share_id={ERDA_SHARE_ID}&current_dir={current_dir}&flags=f"


# CPU fallback: HTTP directory listing — text I/O, no GPU equivalent.
@_retry
def _read(url: str) -> str:
    resp = httpx.get(url, follow_redirects=True, timeout=60.0)
    resp.raise_for_status()
    return resp.text


# CPU fallback: streamed file download — disk I/O, no GPU equivalent.
@_retry
def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.parent / (dest.name + ".partial")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with partial.open("wb") as fh:
            for chunk in resp.iter_bytes(CHUNK):
                fh.write(chunk)
    os.replace(partial, dest)


def _walk_download(current_dir: str, dest_root: Path, full: bool, seen: set[str]) -> None:
    """Recursively mirror `current_dir` on the ERDA share into `dest_root`."""
    if current_dir in seen:
        return
    seen.add(current_dir)
    html = _read(_listing_url(current_dir))
    prefix = f"/share_redirect/{ERDA_SHARE_ID}/"
    for href in _FILE_RE.findall(html):
        rel = href[len(prefix) :] if href.startswith(prefix) else href.lstrip("/")
        if not full and rel.endswith(SKIP_FILE_SUFFIXES):
            logger.info(f"BEND: skip {rel} — precomputed embeddings")
            continue
        out = dest_root / rel
        if out.exists() and out.stat().st_size > 0:
            logger.info(f"BEND: {rel} already present; skip")
            continue
        logger.info(f"BEND: get {rel}")
        _download_file(urljoin(ERDA_BASE, href), out)
    for sub in _DIR_RE.findall(html):
        if sub in {".", current_dir}:
            continue
        if not full and sub.split("/", 1)[0] in SKIP_TOP_DIRS:
            logger.info(f"BEND: skip {sub}/ — baseline model checkpoints")
            continue
        _walk_download(sub, dest_root, full, seen)


def _sync_erda(data_dir: Path, force: bool, full: bool = False) -> Path:
    """Mirror the BEND ERDA data share into `data_dir` — raw data only by default."""
    marker = data_dir / (".bend_data.synced.full" if full else ".bend_data.synced")
    if marker.exists() and not force:
        logger.info(f"BEND data already at {data_dir} (marker {marker.name}); skip")
        return data_dir
    scope = "all data" if full else "source data only"
    logger.info(f"BEND: syncing {scope} from ERDA → {data_dir} (genomes are large)")
    _walk_download(".", data_dir, full, set())
    marker.write_text("done\n")
    return data_dir


def download(
    data_dir: str | Path | None = None,
    force: bool = False,
    full: bool = False,
) -> Path:
    """Clone the BEND repo and mirror its ERDA data share (raw data only).

    `full=True` also pulls `pretrained_models/` (ConvNet / AWD-LSTM / ResNet-LM
    baseline checkpoints) and any precomputed embedding bundles.
    """
    data_dir = Path(data_dir) if data_dir is not None else shared("benchmarks", "bend")
    data_dir.mkdir(parents=True, exist_ok=True)
    _clone_repo(data_dir, force)
    _sync_erda(data_dir, force, full=full)
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="redownload even if cached")
    parser.add_argument(
        "--full",
        action="store_true",
        help="also pull baseline model checkpoints + precomputed embeddings",
    )
    args = parser.parse_args()
    download(force=args.force, full=args.full)
