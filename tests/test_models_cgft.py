from __future__ import annotations

import pytest
import torch
from models.cgft import Model, Tokenizer

# Mamba2 selective-scan kernels are CUDA-only; cgft cannot run on CPU.
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="cgft requires CUDA (Mamba2 kernels)"
)


def _small_model() -> Model:
    return Model(
        d_model=64,
        n_layers_stage_1=1,
        n_heads_stage_1=2,
        n_layers_stage_2=1,
        n_heads_stage_2=2,
        k_max=8,
    ).cuda()


def test_tokenizer_roundtrip() -> None:
    tok = Tokenizer()
    assert tok.pad_token_id == 5
    assert tok.mask_token_id == 6
    ids = tok.encode("ACGTN")
    assert ids.tolist() == [0, 1, 2, 3, 4]
    assert tok.decode(ids) == "ACGTN"


def test_tokenizer_unknown_falls_back_to_unk() -> None:
    tok = Tokenizer()
    ids = tok.encode("X")
    assert ids.tolist() == [tok.unk_token_id]


@requires_cuda
def test_model_forward_shapes() -> None:
    model = _small_model()
    input_ids = torch.randint(0, 5, (2, 32), device="cuda")
    logits, loss, info = model(input_ids)
    assert logits.shape == (2, 32, len(model.tokenizer))
    assert loss is None
    assert set(info.keys()) >= {"lda", "confidence", "g", "boundary", "lambda"}


@requires_cuda
def test_model_mlm_loss() -> None:
    model = _small_model()
    input_ids = torch.randint(0, 5, (2, 32), device="cuda")
    labels = input_ids.clone()
    labels[:, 5:] = -100
    _, loss, _info = model(input_ids, labels=labels)
    assert loss is not None
    assert torch.isfinite(loss)


@requires_cuda
def test_model_param_log() -> None:
    model = _small_model()
    assert model.num_params() > 0
    s = model.summary()
    assert "M params" in s


@requires_cuda
def test_collator_mlm_contract() -> None:
    model = _small_model()
    collator = model.collator()
    batch = collator(["ACGT" * 8, "ACGT" * 6])
    assert set(batch.keys()) == {"input_ids", "labels", "attention_mask"}
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape


@requires_cuda
def test_embed_tokens_shape() -> None:
    model = _small_model()
    out = model.embed_tokens("ACGT" * 8)
    assert out.dim() == 2
    assert out.shape[0] == 32


@requires_cuda
def test_token_logprobs_shape() -> None:
    model = _small_model()
    ids = model.tokenizer.encode("ACGT" * 8).to("cuda")
    lp = model.token_logprobs(ids, batch_size=8)
    assert lp.shape == ids.shape
    assert torch.isfinite(lp).all()
