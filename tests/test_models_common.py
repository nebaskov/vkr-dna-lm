import torch
from models.common import (
    BackboneConfig,
    Block,
    apply_rope,
    init_transformer_weights,
    precompute_rope_frequencies,
)


def test_block_shape_bidirectional():
    cfg = BackboneConfig(n_embd=32, n_head=4, n_layer=1, causal=False)
    block = Block(cfg)
    x = torch.randn(2, 16, 32)
    y = block(x)
    assert y.shape == x.shape


def test_block_shape_causal():
    cfg = BackboneConfig(n_embd=32, n_head=4, n_layer=1, causal=True)
    block = Block(cfg)
    x = torch.randn(2, 16, 32)
    y = block(x)
    assert y.shape == x.shape


def test_block_attention_mask():
    cfg = BackboneConfig(n_embd=32, n_head=4, n_layer=1, causal=False)
    block = Block(cfg)
    x = torch.randn(2, 16, 32)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[1, 8:] = False
    y = block(x, attention_mask=mask)
    assert y.shape == x.shape


def test_rope_round_trip():
    freqs = precompute_rope_frequencies(dim=16, max_len=32)
    x = torch.randn(2, 8, 16)
    y = apply_rope(x, freqs)
    assert y.shape == x.shape
    assert not torch.allclose(x, y)


def test_init_weights_preserves_shape():
    cfg = BackboneConfig(n_embd=16, n_head=2, n_layer=2)
    block = Block(cfg)
    init_transformer_weights(block, n_layer=cfg.n_layer)
    assert block(torch.randn(1, 4, 16)).shape == (1, 4, 16)
