from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from loguru import logger
from utils.paths import shared

DATASETS = (
    "human_enhancers_cohn",
    "human_enhancers_ensembl",
    "human_ensembl_regulatory",
    "human_nontata_promoters",
    "human_ocr_ensembl",
)


# CPU fallback: dataset download from PyPI package; not GPU-relevant.
def download(
    data_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    data_dir = (
        Path(data_dir) if data_dir is not None else shared("benchmarks", "genomic_benchmarks")
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        from genomic_benchmarks.loc2seq import download_dataset
    except ImportError as e:
        raise RuntimeError("Install with: uv pip install genomic-benchmarks") from e
    for name in DATASETS:
        target = data_dir / name
        if target.exists() and any(target.iterdir()) and not force:
            logger.info(f"{name} already at {target}; skip")
            continue
        if force and target.exists():
            logger.info(f"force=True; removing {target}")
            shutil.rmtree(target)
        logger.info(f"Downloading {name}")
        download_dataset(name, version=0, dest_path=str(data_dir))
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="redownload even if cached")
    args = parser.parse_args()
    download(force=args.force)
