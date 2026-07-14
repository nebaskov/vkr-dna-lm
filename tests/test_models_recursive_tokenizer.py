import torch
from models.recursive import Tokenizer


def test_tokenizer_encode_decode_round_trip():
    tok = Tokenizer(d_tok=16, max_len=32, target_tokens=64)
    ids = tok.encode("ACGT")
    assert ids.tolist() == [tok.vocab["A"], tok.vocab["C"], tok.vocab["G"], tok.vocab["T"]]
    assert tok.decode(ids) == "ACGT"


def test_tokenizer_mask_token_id_exists():
    tok = Tokenizer(d_tok=16, max_len=32)
    assert tok.mask_token_id == 2
    assert tok.pad_token_id == 0
    assert tok.bos_token_id == 3


def test_tokenizer_len_is_vocab_size():
    tok = Tokenizer(d_tok=16, max_len=32)
    assert len(tok) == tok.vocab_size


def test_tokenizer_grows_rope_cache_for_long_sequences():
    """Regression: RoPE freq cache must auto-grow when seq_len > initial max_len."""
    tok = Tokenizer(d_tok=16, max_len=32, target_tokens=8, window_size=128)
    assert tok.rope_freqs.shape[0] == 32
    long_ids = torch.randint(4, len(tok), (1, 256))
    out = tok(long_ids)
    assert out["raw_embeddings"].shape == (1, 256, tok.d_tok)
    assert tok.rope_freqs.shape[0] >= 256


def test_tokenizer_reaches_target_under_low_merge_ratio():
    """Regression: with low max_merge_ratio, tokenizer must still compress to <= target_tokens.

    Earlier _num_levels assumed 50% merge per level (log2), but the algorithm only removes
    max_merge_ratio per level, so seq=2048, target=512, ratio=0.30 left ~1003 tokens and broke
    the backbone's positional embedding (size 512).
    """
    tok = Tokenizer(d_tok=16, max_len=512, target_tokens=512, max_merge_ratio=0.30)
    ids = torch.randint(4, len(tok), (1, 2048))
    out = tok(ids)
    assert out["token_embeddings"].shape[1] <= 512


def test_tokenizer_attention_mask_sets_real_lengths():
    """With an attention mask, `lengths` must report real (non-padding) tokens."""
    tok = Tokenizer(d_tok=16, max_len=64, target_tokens=64)  # seq <= target -> no merge
    ids = torch.randint(4, len(tok), (2, 20))
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[0, 12:] = False
    mask[1, 16:] = False
    out = tok(ids, attention_mask=mask)
    assert out["lengths"].tolist() == [12, 16]
    assert tok(ids)["lengths"].tolist() == [20, 20]


def test_tokenizer_forward_returns_expected_keys():
    tok = Tokenizer(d_tok=16, max_len=32, target_tokens=4, max_merge_ratio=0.4, window_size=64)
    ids = torch.tensor([[4, 5, 6, 7, 8, 4, 5, 6]])
    out = tok(ids)
    for key in (
        "token_embeddings",
        "raw_embeddings",
        "spans",
        "selected",
        "scores",
        "starts",
        "ends",
        "lengths",
    ):
        assert key in out
    assert out["token_embeddings"].shape[0] == 1
    assert out["raw_embeddings"].shape == (1, 8, tok.d_tok)


def test_ddp_modes_route_gradient_to_scorer():
    """Plan T1.1: ste/soft modes must route LM-grad-style backprop into score_fn.

    `hard_bce` mode intentionally has *no* gradient path through merge (only via
    the optional BCE aux loss), so we only assert the no-grad outcome on it.
    `ste` and `soft` must produce a non-zero grad on score_fn parameters from
    the merged embeddings alone (no labels, no aux loss).
    """
    for mode, expect_grad in [("hard_bce", False), ("ste", True), ("soft", True)]:
        tok = Tokenizer(
            d_tok=16, d_s=8, max_len=32, target_tokens=4, max_merge_ratio=0.4, ddp_mode=mode
        )
        for p in tok.score_fn.parameters():
            p.grad = None
        ids = torch.tensor([[4, 5, 6, 7, 8, 4, 5, 6]])
        out = tok(ids)
        out["token_embeddings"].sum().backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in tok.score_fn.parameters()
        )
        assert has_grad == expect_grad, f"ddp_mode={mode!r}: expected grad={expect_grad}"


def test_ddp_mode_rejects_unknown_value():
    import pytest

    with pytest.raises(ValueError, match="ddp_mode"):
        Tokenizer(d_tok=16, max_len=32, ddp_mode="not_a_mode")  # type: ignore[arg-type]


def test_merge_kind_swaps_operator_and_grows_params():
    """Plan T1.3: mlp_hadamard must produce the same output shape as linear
    but use more parameters (3·d_tok → d_tok → d_tok vs 2·d_tok → d_tok)."""
    ids = torch.randint(4, 9, (1, 32))
    tok_lin = Tokenizer(
        d_tok=16, max_len=32, target_tokens=8, max_merge_ratio=0.4, merge_kind="linear"
    )
    tok_mlp = Tokenizer(
        d_tok=16, max_len=32, target_tokens=8, max_merge_ratio=0.4, merge_kind="mlp_hadamard"
    )
    n_lin = sum(p.numel() for p in tok_lin.merge_fn.parameters())
    n_mlp = sum(p.numel() for p in tok_mlp.merge_fn.parameters())
    assert n_mlp > n_lin, f"expected mlp_hadamard > linear merge params, got {n_mlp} vs {n_lin}"
    out_lin = tok_lin(ids)
    out_mlp = tok_mlp(ids)
    assert out_lin["token_embeddings"].shape == out_mlp["token_embeddings"].shape


def test_merge_kind_rejects_unknown_value():
    import pytest

    with pytest.raises(ValueError, match="merge_kind"):
        Tokenizer(d_tok=16, max_len=32, merge_kind="hadamard_only")  # type: ignore[arg-type]


def test_use_length_embed_flag_gates_span_pe():
    """Plan T2.1: turning off the length embed must remove SpanPositionalEncoding
    from the parameter tree."""
    on = Tokenizer(d_tok=16, max_len=32, target_tokens=8, use_length_embed=True)
    off = Tokenizer(d_tok=16, max_len=32, target_tokens=8, use_length_embed=False)
    n_on = sum(p.numel() for p in on.span_pe.parameters())
    n_off = sum(p.numel() for p in off.span_pe.parameters())
    assert n_on > 0
    assert n_off == 0
    ids = torch.randint(4, 9, (1, 32))
    assert on(ids)["token_embeddings"].shape == off(ids)["token_embeddings"].shape


def test_use_causal_conv_flag_gates_contextualizer():
    """Plan T2.2: turning off the causal conv must drop its parameters."""
    on = Tokenizer(d_tok=16, max_len=32, target_tokens=8, use_causal_conv=True)
    off = Tokenizer(d_tok=16, max_len=32, target_tokens=8, use_causal_conv=False)
    assert sum(p.numel() for p in on.contextualizer.parameters()) > 0
    assert sum(p.numel() for p in off.contextualizer.parameters()) == 0


def test_max_levels_override_runs_exact_level_count():
    """Plan T2.3: max_levels_override pins level count and bypasses C1 check."""
    tok = Tokenizer(
        d_tok=16, max_len=64, target_tokens=4, max_merge_ratio=0.3, max_levels_override=2
    )
    ids = torch.randint(4, 9, (1, 32))
    out = tok(ids)
    # Exactly 2 levels regardless of target_tokens.
    assert len(out["selected"]) == 2
    # Under-compressed: with ratio=0.3, 2 levels gives 32 * 0.7^2 ≈ 16 tokens >> 4.
    assert out["token_embeddings"].shape[1] > tok.target_tokens


def test_max_levels_override_rejects_non_positive():
    import pytest

    with pytest.raises(ValueError, match="max_levels_override"):
        Tokenizer(d_tok=16, max_len=32, max_levels_override=0)
