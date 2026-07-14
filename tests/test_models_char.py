import torch
from models.char import Model, Tokenizer


def test_tokenizer_roundtrip():
    tok = Tokenizer()
    assert tok.mask_token_id == 2
    ids = tok.encode("ACGTN")
    assert ids.tolist() == [4, 5, 6, 7, 8]
    assert tok.decode(ids) == "ACGTN"


def test_model_forward_shapes():
    model = Model(n_layer=2, n_head=2, n_embd=16, block_size=64)
    input_ids = torch.randint(4, len(model.tokenizer), (2, 16))
    logits, loss, info = model(input_ids)
    assert logits.shape == (2, 16, len(model.tokenizer))
    assert loss is None
    assert info == {}


def test_model_mlm_loss():
    model = Model(n_layer=2, n_head=2, n_embd=16, block_size=64)
    input_ids = torch.randint(4, len(model.tokenizer), (2, 16))
    labels = input_ids.clone()
    labels[:, 5:] = -100
    _, loss, _ = model(input_ids, labels=labels)
    assert loss is not None
    assert torch.isfinite(loss)


def test_model_param_log():
    model = Model(n_layer=2, n_head=2, n_embd=16, block_size=64)
    n = model.num_params()
    assert n > 0
    s = model.summary()
    assert "M params" in s
    assert "Model" in s


def test_collator_mlm_contract():
    model = Model(n_layer=2, n_head=2, n_embd=16, block_size=64)
    collator = model.collator()
    batch = collator(["ACGTACGTACGT", "ACGTACGTAC"])
    assert set(batch.keys()) == {"input_ids", "labels", "attention_mask"}
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    n_masked = (batch["labels"] != -100).sum().item()
    n_total = batch["attention_mask"].sum().item()
    assert n_masked > 0
    assert n_masked / n_total < 0.6
