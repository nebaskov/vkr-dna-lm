import torch
from models.recursive import Model, Tokenizer


def _small_model() -> Model:
    return Model(
        d_tok=16,
        d_backbone=32,
        n_layer=2,
        n_head=2,
        max_len=64,
        dropout=0.0,
    )


def _merging_model() -> Model:
    """A model whose tokenizer actually merges (target_tokens < input length)."""
    tok = Tokenizer(d_tok=16, d_s=8, max_len=64, target_tokens=8, window_size=16)
    return Model(tokenizer=tok, d_backbone=32, n_layer=2, n_head=2, max_len=64, dropout=0.0)


def test_model_param_log():
    model = _small_model()
    assert model.num_params() > 0
    s = model.summary()
    assert "M params" in s
    assert "Model" in s


def test_model_forward_shapes():
    model = _small_model()
    input_ids = torch.randint(4, len(model.tokenizer), (2, 16))
    logits, loss, info = model(input_ids)
    assert logits.shape == (2, 16, len(model.tokenizer))
    assert loss is None
    assert "n_tokens" in info


def test_model_mlm_loss():
    model = _small_model()
    input_ids = torch.randint(4, len(model.tokenizer), (2, 16))
    labels = torch.full_like(input_ids, -100)
    labels[:, 3] = input_ids[:, 3]
    labels[:, 7] = input_ids[:, 7]
    _, loss, _info = model(input_ids, labels=labels)
    assert loss is not None
    assert torch.isfinite(loss)


def test_score_fn_trained_by_lm_loss():
    """The straight-through merge gate must route CE gradient into MergeScore."""
    model = _merging_model()
    input_ids = torch.randint(4, len(model.tokenizer), (2, 32))
    labels = torch.full_like(input_ids, -100)
    labels[:, ::4] = input_ids[:, ::4]
    _, loss, info = model(input_ids, labels=labels)
    assert info["scores"]  # merging actually happened
    assert loss is not None
    loss.backward()
    grads = [p.grad for p in model.tokenizer.score_fn.parameters()]
    assert all(g is not None for g in grads)
    assert any(bool((g.abs() > 0).any()) for g in grads)


def test_pool_excludes_padding():
    """pool() over a padded batch must equal pooling the real prefix alone."""
    model = _small_model()  # max_len 64, no merging for short inputs
    model.eval()
    real = torch.randint(4, len(model.tokenizer), (1, 12))
    pad = torch.full((1, 8), model.tokenizer.pad_token_id)
    padded = torch.cat([real, pad], dim=1)
    mask = torch.cat(
        [torch.ones(1, 12, dtype=torch.bool), torch.zeros(1, 8, dtype=torch.bool)], dim=1
    )
    with torch.no_grad():
        pooled_padded = model.pool(padded, attention_mask=mask)
        pooled_real = model.pool(real, attention_mask=torch.ones(1, 12, dtype=torch.bool))
    assert torch.allclose(pooled_padded, pooled_real, atol=1e-4)


def test_model_collator_returns_mlm_keys():
    model = _small_model()
    collator = model.collator()
    batch = collator(["ACGTACGT", "ACGTACGTAC"])
    assert set(batch.keys()) == {"input_ids", "labels", "attention_mask"}
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
