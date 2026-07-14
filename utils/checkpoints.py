from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf


def save_tokenizer_state(model: object, out_dir: Path) -> None:
    """Persist tokenizer state next to the run's checkpoints, if it has one."""
    tok = getattr(model, "tokenizer", None)
    if tok is None or not hasattr(tok, "save"):
        return
    target = out_dir / "tokenizer.json"
    try:
        tok.save(target)
        if target.exists():
            logger.info(f"tokenizer state → {target}")
    except Exception as e:
        logger.warning(f"tokenizer.save failed: {e}")


def load_tokenizer_state(model: object, ckpt_path: Path) -> None:
    """Restore tokenizer state from `<run_dir>/tokenizer.json` if present."""
    tok = getattr(model, "tokenizer", None)
    if tok is None or not hasattr(tok, "load"):
        return
    src = ckpt_path.parent.parent / "tokenizer.json"
    if src.exists():
        tok.load(src)
        logger.info(f"tokenizer state ← {src}")


_RUNS_DIR = Path("outputs/runs")
_KEY_MODEL_FIELDS = (
    "n_layer",
    "n_head",
    "n_embd",
    "block_size",
    "vocab_size",
    "d_tok",
    "d_backbone",
)


def resolve_checkpoint(
    spec: str | None,
    model_name: str,
    runs_dir: Path = _RUNS_DIR,
    prefer: tuple[str, ...] = ("best.pt", "final.pt"),
) -> Path:
    """Locate a checkpoint to evaluate.

    Args:
        spec: explicit path, run dir, or run id; `None` triggers auto-discovery.
        model_name: hydra model choice (`char`, `bpe`, `recursive`); used as a
            run-dir suffix during auto-discovery.
        runs_dir: parent of all run dirs.
        prefer: ordered checkpoint filenames to look for inside a run.

    Returns:
        Resolved `.pt` path.

    Raises:
        FileNotFoundError: when no candidate checkpoint exists.
    """
    if spec:
        path = Path(spec)
        if path.is_file():
            return path
        if path.is_dir():
            return _first_existing(path / "checkpoints", prefer, spec)
        # Treat as run id under runs_dir.
        return _first_existing(runs_dir / spec / "checkpoints", prefer, spec)

    # Auto-discover: pick the latest run dir matching the model name.
    if not runs_dir.exists():
        raise FileNotFoundError(f"no runs at {runs_dir}; train first or pass checkpoint=...")
    candidates = sorted(runs_dir.glob(f"*_{model_name}"))
    for run in reversed(candidates):
        ckpt_dir = run / "checkpoints"
        if not ckpt_dir.exists():
            continue
        for name in prefer:
            p = ckpt_dir / name
            if p.exists():
                return p
    raise FileNotFoundError(
        f"no checkpoint found under {runs_dir}/*_{model_name}/checkpoints/{{{','.join(prefer)}}}; "
        f"pass checkpoint=<path|run_id>"
    )


def _first_existing(ckpt_dir: Path, prefer: tuple[str, ...], spec: str) -> Path:
    for name in prefer:
        p = ckpt_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no {prefer} under {ckpt_dir} (spec={spec!r})")


def load_into(model: Any, path: Path) -> dict[str, Any]:
    """Load a checkpoint into `model.state_dict()`; return the full saved dict."""
    state: dict[str, Any] = torch.load(
        path, map_location=next(model.parameters()).device, weights_only=False
    )
    sd = _remap_legacy_keys(state["model"], model.state_dict())
    model.load_state_dict(sd)
    return state


def _remap_legacy_keys(saved: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Patch saved state_dict for the `decoder.X` → `decoder._impl.X` rename.

    Older recursive checkpoints (pre `Decoder._impl` wrapper) saved decoder params
    at the flat `decoder.*` prefix. Newer code nests them under `_impl`. Reshape
    on load so old checkpoints keep working without a separate migration script.
    """
    if not any(k.startswith("decoder._impl.") for k in current):
        return saved
    if any(k.startswith("decoder._impl.") for k in saved):
        return saved
    out: dict[str, Any] = {}
    for k, v in saved.items():
        if k.startswith("decoder.") and not k.startswith("decoder._impl."):
            out[f"decoder._impl.{k[len('decoder.') :]}"] = v
        else:
            out[k] = v
    return out


def load_pretrained(cfg: DictConfig, model: Any, model_name: str) -> tuple[dict[str, Any], Path]:
    """Resolve + load a pretrained checkpoint and run the compat check.

    Shared by `mode=eval` and `mode=finetune`. Mutates `model` in place (moves
    to device + loads state_dict). Returns `(state, ckpt_path)`.
    """
    ckpt_path = resolve_checkpoint(cfg.get("checkpoint"), model_name)
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    load_tokenizer_state(model, ckpt_path)
    state = load_into(model, ckpt_path)
    if not cfg.get("eval_skip_compat_check", False):
        assert_compatible(cfg, state.get("full_config"))
    logger.info(f"loaded iter={state.get('iter_num', '?')} from {ckpt_path} → {device}")
    return state, ckpt_path


def assert_compatible(eval_cfg: DictConfig, train_cfg: dict[str, Any] | None) -> None:
    """Compare the eval-time model config against the one stored in the checkpoint.

    Mismatched `_target_` or vocabulary size is a hard failure; differing
    architecture knobs (n_layer, n_embd, ...) are a hard failure too because
    the state_dict shape would not match. Other fields warn.

    A checkpoint with `train_cfg["finetune"]` carries a task-specific
    classification head — that's a per-task addition on top of the pretrain
    arch, not an architecture change, so we still compare the *backbone* knobs
    but emit an INFO line noting we're loading a FT'd ckpt.
    """
    if not train_cfg or "model" not in train_cfg:
        logger.warning("checkpoint has no embedded config; skipping compatibility check")
        return
    if "finetune" in train_cfg:
        ft = train_cfg["finetune"]
        logger.info(
            f"loading FT checkpoint for task={ft.get('task')!r} "
            f"(num_classes={ft.get('num_classes')})"
        )
    eval_target = OmegaConf.select(eval_cfg, "model._target_")
    train_target = train_cfg["model"].get("_target_")
    if eval_target != train_target:
        raise RuntimeError(
            f"model class mismatch — checkpoint trained {train_target!r}, "
            f"eval requested {eval_target!r}"
        )
    diffs: list[str] = []
    for field in _KEY_MODEL_FIELDS:
        eval_v = OmegaConf.select(eval_cfg, f"model.{field}")
        train_v = train_cfg["model"].get(field)
        if eval_v is None or train_v is None:
            continue
        if eval_v != train_v:
            diffs.append(f"  model.{field}: train={train_v} eval={eval_v}")
    if diffs:
        raise RuntimeError("model architecture differs from checkpoint:\n" + "\n".join(diffs))
