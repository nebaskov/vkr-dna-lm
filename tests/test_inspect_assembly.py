"""Smoke test for tools/inspect_assembly.inspect_one.

Uses a freshly-initialised recursive model — no checkpoint required — to
exercise the shape of the summary dict.
"""

from __future__ import annotations

import pytest
import torch
from models.recursive import Model, Tokenizer
from tools.inspect_assembly import inspect_one

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="recursive model is GPU-only by doctrine"
)


@requires_cuda
def test_inspect_one_shapes() -> None:
    # Small enough to run fast: 256 bp input, target 64 tokens → 4x compression
    # over a handful of merge levels (exercises the level_stats branch).
    tokenizer = Tokenizer(
        d_tok=16,
        d_s=8,
        target_tokens=64,
        max_len=256,
        use_windowed_ddp=False,
    )
    model = Model(tokenizer=tokenizer, d_tok=16, d_backbone=32, n_layer=1, n_head=2, max_len=64)
    model.to("cuda").eval()

    seq = "ACGT" * 64  # 256 bp
    r = inspect_one(model, seq)

    assert r["n_bp"] == 256
    assert 1 <= r["n_tokens"] <= 64
    assert r["compression_ratio"] >= 1.0
    assert len(r["tokens"]) == r["n_tokens"]
    # bp substring must reconstruct from the full sequence by start/end.
    for tok in r["tokens"]:
        assert tok["bp"] == seq[tok["start"] : tok["end"] + 1]
        assert tok["length"] == tok["end"] - tok["start"] + 1
    # At least one merge level should have fired (256 > 64).
    assert r["levels"], "expected merge levels for seq_len > target_tokens"
    for lvl in r["levels"]:
        assert 0 <= lvl["merge_ratio"] <= 1.0
