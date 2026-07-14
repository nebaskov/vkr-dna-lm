from __future__ import annotations

import torch


def _check(model, seq: str = "ACGT" * 8) -> None:
    model.eval()
    ids = model.tokenizer.encode(seq).to(model.device)
    lp = model.token_logprobs(ids, batch_size=8)
    assert lp.shape == (ids.shape[0],)
    assert lp.dtype == torch.float32
    assert torch.isfinite(lp).all()
    assert (lp <= 1e-4).all()  # log-probabilities are <= 0 (small numerical slack)


def test_char_token_logprobs_mlm():
    from models.char import Model

    _check(Model(n_layer=1, n_head=2, n_embd=16, block_size=64))


def test_char_token_logprobs_causal():
    from models.char import Model

    _check(Model(n_layer=1, n_head=2, n_embd=16, block_size=64, causal=True))


def test_bpe_token_logprobs_mlm():
    from models.bpe import Model

    _check(Model(n_layer=1, n_head=2, n_embd=16, block_size=64))


def test_recursive_token_logprobs():
    from models.recursive import Model

    _check(Model(n_layer=1, n_head=2, d_tok=8, d_backbone=16, max_len=64))


def test_masked_pseudo_nll_is_a_float():
    from evaluators.scoring import masked_pseudo_nll
    from models.char import Model

    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=64)
    model.eval()
    val = masked_pseudo_nll(model, "ACGT" * 8, batch_size=8)
    assert isinstance(val, float)
    assert val >= -1e-4  # mean negative log-likelihood is >= 0


def _check_embed(model, seq: str = "ACGT" * 8) -> None:
    model.eval()
    e = model.embed_tokens(seq)
    assert e.ndim == 2
    assert e.shape[0] >= 1
    assert torch.isfinite(e).all()


def test_char_embed_tokens():
    from models.char import Model

    m = Model(n_layer=1, n_head=2, n_embd=16, block_size=64)
    _check_embed(m)
    assert m.embed_tokens("ACGT" * 8).shape[1] == 16


def test_bpe_embed_tokens():
    from models.bpe import Model

    _check_embed(Model(n_layer=1, n_head=2, n_embd=16, block_size=64))


def test_recursive_embed_tokens():
    from models.recursive import Model

    m = Model(n_layer=1, n_head=2, d_tok=8, d_backbone=16, max_len=64)
    _check_embed(m)
    assert m.embed_tokens("ACGT" * 8).shape[1] == 16
