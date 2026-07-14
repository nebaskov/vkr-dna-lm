from __future__ import annotations

import pytest
import torch
from models.cif import Model, Tokenizer

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="cif test runs on cuda for speed"
)


def _small_model(device: str = "cpu") -> Model:
    model = Model(
        d_model=32,
        conv_kernel=3,
        conv_dilations=(1, 2),
        cif_target_factor=4.0,
        d_backbone=32,
        n_layer=2,
        n_head=2,
        block_size=64,
        dropout=0.0,
        decoder_conv_layers=1,
        decoder_conv_kernel=3,
    )
    return model.to(device)


def test_tokenizer_roundtrip() -> None:
    tok = Tokenizer()
    ids = tok.encode("ACGTN")
    assert ids.tolist() == [4, 5, 6, 7, 8]
    assert tok.decode(ids) == "ACGTN"
    assert tok.mask_token_id == 2
    assert tok.pad_token_id == 0
    assert len(tok) == 9


def test_model_forward_shapes_cpu() -> None:
    model = _small_model()
    seq_len = 32
    input_ids = torch.randint(4, 9, (2, seq_len))  # DNA bases only (4-8)
    logits, loss, info = model(input_ids)
    assert logits.shape == (2, seq_len, len(model.tokenizer))
    assert loss is None
    assert set(info.keys()) >= {"p", "alphas", "cif_lengths", "token_padding_mask"}


def test_model_mlm_loss_cpu() -> None:
    model = _small_model()
    seq_len = 32
    input_ids = torch.randint(4, 9, (2, seq_len))
    labels = input_ids.clone()
    labels[:, seq_len // 2 :] = -100
    _, loss, info = model(input_ids, labels=labels)
    assert loss is not None
    assert torch.isfinite(loss)
    assert "aux_loss" in info
    assert "qty_loss" in info
    assert "comp_loss" in info


def test_lambda_qty_nonzero_cpu() -> None:
    model = _small_model()
    model.lambda_qty = 1.0
    seq_len = 32
    input_ids = torch.randint(4, 9, (2, seq_len))
    labels = input_ids.clone()
    labels[:, seq_len // 2 :] = -100
    _, loss, info = model(input_ids, labels=labels)
    assert loss is not None
    assert torch.isfinite(loss)
    assert float(info["qty_loss"].detach()) >= 0.0


def test_conservation_changes_comp_loss_cpu() -> None:
    model = _small_model()
    model.lambda_comp = 1.0
    seq_len = 32
    input_ids = torch.randint(4, 9, (2, seq_len))
    labels = input_ids.clone()
    labels[:, seq_len // 2 :] = -100
    cons_zero = torch.zeros(2, seq_len)  # non-conserved -> comp = mean(p) > 0
    _, _, info_zero = model(input_ids, labels=labels, conservation=cons_zero)
    cons_ones = torch.ones(2, seq_len)   # fully conserved -> comp = (1-1)*p = 0
    _, _, info_ones = model(input_ids, labels=labels, conservation=cons_ones)
    assert float(info_ones["comp_loss"]) < float(info_zero["comp_loss"])


def test_param_log() -> None:
    model = _small_model()
    assert model.num_params() > 0
    assert "M params" in model.summary()


def test_collator_mlm_contract() -> None:
    model = _small_model()
    collator = model.collator()
    batch = collator(["ACGT" * 8, "ACGT" * 6])
    assert set(batch.keys()) == {"input_ids", "labels", "attention_mask"}


def test_embed_tokens_shape_cpu() -> None:
    model = _small_model()
    out = model.embed_tokens("ACGT" * 8)
    assert out.dim() == 2
    assert out.shape[0] == 32
