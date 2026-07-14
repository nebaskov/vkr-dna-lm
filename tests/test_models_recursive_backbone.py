import torch
from models.common import BackboneConfig
from models.recursive import Backbone


def test_backbone_shape_preserved():
    cfg = BackboneConfig(block_size=32, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    bb = Backbone(cfg)
    x = torch.randn(2, 8, 16)
    y = bb(x)
    assert y.shape == x.shape
    assert bb.num_params() > 0
    assert "M params" in bb.summary()
