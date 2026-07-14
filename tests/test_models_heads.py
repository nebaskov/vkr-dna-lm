from __future__ import annotations

import torch
from models.heads import ClassifierHead
from models.recursive import Model, Tokenizer


def _small_model() -> Model:
    tok = Tokenizer(
        d_tok=16, d_s=8, max_merge_ratio=0.30, target_tokens=16, max_len=32, window_size=32
    )
    return Model(tokenizer=tok, d_backbone=16, n_layer=1, n_head=2, max_len=32)


def test_head_forward_shape_and_loss() -> None:
    model = _small_model()
    head = ClassifierHead(model, num_classes=3, d_backbone=16)
    ids = torch.randint(4, 9, (2, 32))
    labels = torch.tensor([0, 2])
    logits, loss, info = head(ids, labels=labels)
    assert logits.shape == (2, 3)
    assert loss is not None
    assert torch.isfinite(loss)
    assert loss.requires_grad
    assert info == {}


def test_head_no_labels_returns_none_loss() -> None:
    model = _small_model()
    head = ClassifierHead(model, num_classes=2, d_backbone=16)
    logits, loss, _ = head(torch.randint(4, 9, (1, 32)))
    assert loss is None
    assert logits.shape == (1, 2)


def test_head_num_params_matches_classifier_plus_backbone() -> None:
    model = _small_model()
    head = ClassifierHead(model, num_classes=2, d_backbone=16)
    head_only = sum(p.numel() for p in head.classifier.parameters())
    assert head_only == 16 * 2 + 2  # Linear(16, 2) weight + bias
    assert head.num_params(trainable_only=True) > head_only  # includes model params


def test_pool_raises_for_base_model_default() -> None:
    """Plain Model.pool() raises; only models that override it support FT."""
    import pytest
    from models.base import Model as BaseModel

    class StubModel(BaseModel):
        tokenizer = None  # type: ignore[assignment]

        def forward(self, input_ids, labels=None):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        def collator(self):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        def token_logprobs(self, input_ids, *, batch_size=128):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        def embed_tokens(self, seq):  # type: ignore[no-untyped-def]
            raise NotImplementedError

    stub = StubModel()
    stub._dummy = torch.nn.Parameter(torch.zeros(1))  # type: ignore[attr-defined]
    with pytest.raises(NotImplementedError):
        stub.pool(torch.zeros((1, 4), dtype=torch.long))
