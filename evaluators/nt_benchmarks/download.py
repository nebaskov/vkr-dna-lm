from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger
from utils.paths import shared

DATASET_REVISED = "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised"
DATASET_ORIGINAL = "InstaDeepAI/nucleotide_transformer_downstream_tasks"


# CPU fallback: HF datasets fetch is text I/O — allow-listed in AGENTS.md.
def download(
    data_dir: str | Path | None = None,
    revised: bool = True,
    force: bool = False,
) -> Path:
    """Cache the NT downstream tasks dataset locally.

    The revised dataset is a single-config corpus with a `task` column;
    one `load_dataset` call caches all 18 tasks. Set `force=True` to
    redownload even when a sentinel marks completion.
    """
    data_dir = Path(data_dir) if data_dir is not None else shared("benchmarks", "nt_benchmarks")
    data_dir.mkdir(parents=True, exist_ok=True)
    marker = data_dir / (".downloaded.revised" if revised else ".downloaded.original")
    if marker.exists() and not force:
        logger.info(f"NT benchmarks already at {data_dir} (marker {marker.name}); skip")
        return data_dir
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError("Install with: uv pip install datasets") from e
    dataset_id = DATASET_REVISED if revised else DATASET_ORIGINAL
    cache = data_dir / "hf"
    logger.info(f"fetching {dataset_id} → {cache}")
    load_dataset(dataset_id, cache_dir=str(cache))
    marker.write_text("done\n")
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="redownload even if cached")
    args = parser.parse_args()
    download(force=args.force)
