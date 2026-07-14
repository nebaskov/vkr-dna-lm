import torch
from models.recursive import Decoder


def test_decoder_outputs_per_bp_logits() -> None:
    vocab_size = 9
    d_back = 16
    d_tok = 8
    dec = Decoder(d_backbone=d_back, d_tok=d_tok, vocab_size=vocab_size, dropout=0.0)
    b, length, n_tok = 2, 6, 3
    input_ids = torch.randint(4, vocab_size, (b, length))
    backbone_out = torch.randn(b, n_tok, d_back)
    starts = torch.tensor([[0, 2, 4], [0, 3, 5]], dtype=torch.long)
    lengths = torch.tensor([3, 3], dtype=torch.long)
    raw_embs = torch.randn(b, length, d_tok)
    logits = dec(
        input_ids=input_ids,
        backbone_out=backbone_out,
        starts=starts,
        lengths=lengths,
        raw_embs=raw_embs,
        bos_token_id=3,
        causal=False,
    )
    assert logits.shape == (b, length, vocab_size)


def test_decoder_distinguishes_co_span_positions() -> None:
    """Two bp in the same span, same content, zero skip must still get different
    logits -- via the explicit intra-span offset embedding, not a RoPE phase."""
    torch.manual_seed(0)
    dec = Decoder(d_backbone=16, d_tok=8, vocab_size=9, dropout=0.0)
    b, length, n_tok = 1, 4, 2
    input_ids = torch.full((b, length), 4)  # identical content everywhere
    backbone_out = torch.randn(b, n_tok, 16)
    starts = torch.tensor([[0, 2]], dtype=torch.long)  # span 0 = bp 0,1
    lengths = torch.tensor([2], dtype=torch.long)
    raw_embs = torch.zeros(b, length, 8)  # kill the skip signal
    logits = dec(
        input_ids=input_ids,
        backbone_out=backbone_out,
        starts=starts,
        lengths=lengths,
        raw_embs=raw_embs,
        bos_token_id=3,
        causal=False,
    )
    assert not torch.allclose(logits[0, 0], logits[0, 1])


def test_decoder_kinds_have_matching_io_shape_and_growing_params() -> None:
    """Plan T1.4: cross_attn must match per_bp's input/output contract and
    use more parameters."""
    import torch as _t

    vocab_size, d_back, d_tok = 9, 16, 8
    b, length, n_tok = 2, 6, 3
    input_ids = _t.randint(4, vocab_size, (b, length))
    backbone_out = _t.randn(b, n_tok, d_back)
    starts = _t.tensor([[0, 2, 4], [0, 3, 5]], dtype=_t.long)
    lengths = _t.tensor([3, 3], dtype=_t.long)
    raw_embs = _t.randn(b, length, d_tok)

    dec_per_bp = Decoder(
        d_backbone=d_back, d_tok=d_tok, vocab_size=vocab_size, dropout=0.0, kind="per_bp"
    )
    dec_xattn = Decoder(
        d_backbone=d_back, d_tok=d_tok, vocab_size=vocab_size, dropout=0.0, kind="cross_attn"
    )
    out_per = dec_per_bp(
        input_ids=input_ids,
        backbone_out=backbone_out,
        starts=starts,
        lengths=lengths,
        raw_embs=raw_embs,
        bos_token_id=3,
        causal=False,
    )
    out_xat = dec_xattn(
        input_ids=input_ids,
        backbone_out=backbone_out,
        starts=starts,
        lengths=lengths,
        raw_embs=raw_embs,
        bos_token_id=3,
        causal=False,
    )
    assert out_per.shape == out_xat.shape == (b, length, vocab_size)
    n_per = sum(p.numel() for p in dec_per_bp.parameters())
    n_xat = sum(p.numel() for p in dec_xattn.parameters())
    assert n_xat > n_per, f"cross_attn params {n_xat} should exceed per_bp {n_per}"


def test_decoder_cross_attn_rejects_causal() -> None:
    import pytest

    dec = Decoder(d_backbone=16, d_tok=8, vocab_size=9, dropout=0.0, kind="cross_attn")
    with pytest.raises(NotImplementedError, match="causal"):
        dec(
            input_ids=torch.zeros(1, 4, dtype=torch.long),
            backbone_out=torch.zeros(1, 2, 16),
            starts=torch.tensor([[0, 2]]),
            lengths=torch.tensor([2]),
            raw_embs=torch.zeros(1, 4, 8),
            bos_token_id=3,
            causal=True,
        )


def test_decoder_rejects_unknown_kind() -> None:
    import pytest

    with pytest.raises(ValueError, match="decoder kind"):
        Decoder(d_backbone=16, d_tok=8, vocab_size=9, kind="random")  # type: ignore[arg-type]
