r"""Inspect assembled tokens from a trained recursive checkpoint.

Loads `<run>/config.yaml`, instantiates the model, restores weights from a
checkpoint, runs the tokenizer over a few chm13 samples with `merge=True`,
and reports the assembled token boundaries plus per-level merge statistics.
Use this to verify the merge mechanism learned non-trivial structure (see
[models/recursive/REVISION.md](../models/recursive/REVISION.md)) before
spending GPU-hours on an ablation sweep.

Usage:
    uv run python tools/inspect_assembly.py \
        --run outputs/runs/2026-05-22_15-43-01_recursive \
        --indices 0 1000 5000 \
        --out /tmp/assembly.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from hydra.utils import instantiate
from loguru import logger
from omegaconf import OmegaConf
from torch import Tensor, nn
from utils.paths import register_resolvers

register_resolvers(REPO_ROOT)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(run_dir: Path, ckpt_name: str) -> tuple[nn.Module, dict[str, Any]]:
    cfg = OmegaConf.load(run_dir / "config.yaml")
    model = cast(nn.Module, instantiate(cfg.model))
    device = _device()
    model.to(device).eval()
    ckpt_path = run_dir / "checkpoints" / ckpt_name
    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    meta: dict[str, Any] = {"cfg": cfg, "iter_num": ckpt.get("iter_num"), "ckpt_path": ckpt_path}
    return model, meta


def _samples(cfg: Any, indices: list[int]) -> list[str]:
    dataset = instantiate(cfg.data)
    dataset.load()
    return [str(dataset[i]) for i in indices]


@torch.no_grad()
def inspect_one(model: nn.Module, seq: str) -> dict[str, Any]:
    """Run the tokenizer over one bp string and summarise the assembly.

    Pure helper — no checkpoint loading — so a test can call it with a
    freshly-initialised model.
    """
    tokenizer = cast(Any, model).tokenizer
    ids = cast(Tensor, tokenizer.encode(seq)).unsqueeze(0).to(_device())
    out: dict[str, Any] = tokenizer(ids, merge=True)
    starts = cast(Tensor, out["starts"])[0].tolist()
    ends = cast(Tensor, out["ends"])[0].tolist()
    valid = int(cast(Tensor, out["lengths"])[0].item())

    tokens = [
        {
            "start": int(starts[i]),
            "end": int(ends[i]),
            "length": int(ends[i] - starts[i] + 1),
            "bp": seq[int(starts[i]) : int(ends[i]) + 1],
        }
        for i in range(valid)
    ]

    level_stats: list[dict[str, Any]] = []
    for lvl, (sel, scores) in enumerate(
        zip(cast(list[Tensor], out["selected"]), cast(list[Tensor], out["scores"]), strict=True)
    ):
        sel_b = sel[0]
        sco_b = scores[0]
        n_pairs = int(sel_b.numel())
        n_sel = int(sel_b.sum().item())
        sel_mean = float(sco_b[sel_b].mean().item()) if n_sel > 0 else float("nan")
        unsel_mean = float(sco_b[~sel_b].mean().item()) if n_sel < n_pairs else float("nan")
        level_stats.append(
            {
                "level": lvl,
                "n_pairs": n_pairs,
                "n_selected": n_sel,
                "merge_ratio": n_sel / max(n_pairs, 1),
                "selected_score_mean": sel_mean,
                "unselected_score_mean": unsel_mean,
            }
        )

    length_hist: Counter[int] = Counter(cast(int, t["length"]) for t in tokens)
    return {
        "n_bp": len(seq),
        "n_tokens": valid,
        "compression_ratio": len(seq) / max(valid, 1),
        "length_hist": dict(sorted(length_hist.items())),
        "tokens": tokens,
        "levels": level_stats,
    }


def _print_report(idx: int, r: dict[str, Any], dump_tokens: bool) -> None:
    print(
        f"\n=== sample idx={idx} | bp={r['n_bp']} | tokens={r['n_tokens']} | "
        f"compression={r['compression_ratio']:.1f}x ==="
    )
    for lvl in r["levels"]:
        print(
            f"  level {lvl['level']}: {lvl['n_selected']:>5}/{lvl['n_pairs']:<5} "
            f"selected (ratio {lvl['merge_ratio']:.3f}) | "
            f"score(sel)={lvl['selected_score_mean']:+.3f} "
            f"score(unsel)={lvl['unselected_score_mean']:+.3f}"
        )
    print(f"  token-length hist: {r['length_hist']}")
    if dump_tokens:
        for t in r["tokens"][:20]:
            print(f"    [{t['start']:>5}-{t['end']:<5}] len={t['length']:>2} bp={t['bp']}")
        if len(r["tokens"]) > 20:
            print(f"    ... and {len(r['tokens']) - 20} more tokens")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", required=True, type=Path, help="run dir containing config.yaml and checkpoints/"
    )
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--out", type=Path, default=None, help="optional JSON dump path")
    p.add_argument("--tokens", action="store_true", help="print per-token bp strings")
    args = p.parse_args(argv)

    model, meta = _load_model(args.run, args.ckpt)
    logger.info(f"loaded {meta['ckpt_path']} (iter={meta['iter_num']}) → {_device()}")
    seqs = _samples(meta["cfg"], list(args.indices))
    logger.info(f"sampled {len(seqs)} sequences, each {len(seqs[0])} bp")

    results: list[dict[str, Any]] = []
    for idx, seq in zip(args.indices, seqs, strict=True):
        r = inspect_one(model, seq)
        r["dataset_idx"] = int(idx)
        results.append(r)
        _print_report(int(idx), r, dump_tokens=bool(args.tokens))

    if args.out is not None:
        args.out.write_text(json.dumps(results, indent=2))
        logger.info(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
