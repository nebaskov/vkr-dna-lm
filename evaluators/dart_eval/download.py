from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from utils.env import load_env
from utils.paths import shared

if TYPE_CHECKING:
    import synapseclient

REPO = "https://github.com/kundajelab/DART-Eval.git"
SYNAPSE_PROJECT = "syn59522070"  # patel2024dart — DART-Eval umbrella project on Synapse

# What counts as "source data" on the DART-Eval Synapse project:
#   <root>/refs/...                  genome references (shared by all tasks)
#   <root>/task_*/input_data/...     raw per-task inputs (bed, meme, variant tsv)
#   <root>/task_*/<loose files>      e.g. the packaged data.h5
# Everything else under a task dir — processed_inputs/, processed_data/,
# embeddings/, clustering/, outputs/, … — is regenerable from input_data + refs
# by the upstream pipeline, or holds the other models' results. Pruned unless
# full=True, which mirrors the whole project.
SHARED_DIRS = frozenset({"refs"})  # top-level dirs to keep besides task_*
TASK_INPUT_DIRS = frozenset({"input_data", "processed_inputs"})  # subdirs kept inside task_* dirs

FOLDER_TYPE = "org.sagebionetworks.repo.model.Folder"


def _clone_repo(data_dir: Path, force: bool) -> Path:
    repo_dir = data_dir / "repo"
    if repo_dir.exists() and not force:
        logger.info(f"DART-Eval repo already at {repo_dir}; skip")
        return repo_dir
    if force and repo_dir.exists():
        logger.info(f"force=True; removing {repo_dir}")
        subprocess.run(["rm", "-rf", str(repo_dir)], check=True)
    logger.info(f"cloning DART-Eval → {repo_dir}")
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(repo_dir)], check=True)
    return repo_dir


def _keep_dir(rel_parts: tuple[str, ...]) -> bool:
    """Whether to descend into a folder at `rel_parts` relative to the project root."""
    if len(rel_parts) == 1:
        name = rel_parts[0]
        return name in SHARED_DIRS or name.startswith("task_")
    if len(rel_parts) == 2 and rel_parts[0].startswith("task_"):
        return rel_parts[1] in TASK_INPUT_DIRS
    return True  # deeper, or under refs/ — already inside a kept subtree


def _walk_download(
    syn: synapseclient.Synapse, parent_id: str, dest: Path, rel_parts: tuple[str, ...]
) -> None:
    """Recursively download `parent_id` into `dest`, keeping only source-data subtrees."""
    dest.mkdir(parents=True, exist_ok=True)
    for child in syn.getChildren(parent_id, includeTypes=["folder", "file"]):
        name, child_id, child_type = child["name"], child["id"], child["type"]
        if child_type == FOLDER_TYPE:
            child_parts = (*rel_parts, name)
            if not _keep_dir(child_parts):
                logger.info(
                    f"Synapse: prune {'/'.join(child_parts)}/ ({child_id}) — not source data"
                )
                continue
            _walk_download(syn, child_id, dest / name, child_parts)
        else:
            logger.info(f"Synapse: get {'/'.join((*rel_parts, name))} ({child_id})")
            syn.get(child_id, downloadLocation=str(dest), ifcollision="keep.local")


def _sync_synapse(data_dir: Path, force: bool, full: bool = False) -> Path:
    """Pull DART-Eval source data from Synapse into `<data_dir>/synapse/`.

    By default only the raw inputs are fetched (`refs/`, each `task_*/input_data/`,
    and loose per-task files); processed/intermediate/results folders are pruned.
    Pass `full=True` to mirror the whole `SYNAPSE_PROJECT` instead.
    """
    load_env()
    token = os.environ.get("SYNAPSE_AUTH_TOKEN")
    if not token:
        raise RuntimeError(
            "SYNAPSE_AUTH_TOKEN not set; add it to .env.shared or .env. "
            "Get a token at https://www.synapse.org/PersonalAccessTokens.html"
        )
    target = data_dir / "synapse"
    marker = data_dir / (".synapse.synced.full" if full else ".synapse.synced")
    if marker.exists() and not force:
        logger.info(f"DART-Eval Synapse data already at {target} (marker {marker.name}); skip")
        return target
    target.mkdir(parents=True, exist_ok=True)
    try:
        import synapseclient
    except ImportError as e:
        raise RuntimeError("Install with: uv pip install synapseclient") from e
    syn = synapseclient.Synapse(silent=True)
    logger.info("Synapse: authenticating via SYNAPSE_AUTH_TOKEN")
    syn.login(authToken=token)
    if full:
        from synapseutils import syncFromSynapse

        logger.info(f"Synapse: full sync {SYNAPSE_PROJECT} → {target} (this can take a while)")
        syncFromSynapse(syn, SYNAPSE_PROJECT, path=str(target))
    else:
        logger.info(f"Synapse: syncing source data only from {SYNAPSE_PROJECT} → {target}")
        _walk_download(syn, SYNAPSE_PROJECT, target, ())
    marker.write_text("done\n")
    return target


def download(
    data_dir: str | Path | None = None,
    force: bool = False,
    full: bool = False,
) -> Path:
    """Clone the DART-Eval repo and pull its Synapse source data.

    `full=True` also mirrors the processed/intermediate files and the precomputed
    embeddings / predictions / checkpoints of every model the paper evaluated.
    """
    data_dir = Path(data_dir) if data_dir is not None else shared("benchmarks", "dart_eval")
    data_dir.mkdir(parents=True, exist_ok=True)
    _clone_repo(data_dir, force)
    _sync_synapse(data_dir, force, full=full)
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="redownload even if cached")
    parser.add_argument(
        "--full",
        action="store_true",
        help="also mirror processed files + baseline models' embeddings/predictions/checkpoints",
    )
    args = parser.parse_args()
    download(force=args.force, full=args.full)
