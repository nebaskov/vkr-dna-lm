import torch
from evaluators.scoring import (
    class_conditional_nll_accuracy,
    per_token_nll,
    zero_shot_likelihood_accuracy,
)
from models.char import Model


def _tiny_model():
    return Model(n_layer=1, n_head=2, n_embd=16, block_size=64)


def test_per_token_nll_returns_finite_scalar():
    model = _tiny_model()
    nll = per_token_nll(model, "ACGTACGT")
    assert nll.dim() == 0
    assert torch.isfinite(nll)


def test_zero_shot_binary_accuracy_in_unit_range():
    model = _tiny_model()
    seqs = ["ACGTACGT", "TTTTTTTT", "ACGTACGT", "GCGCGCGC"]
    labels = torch.tensor([1, 0, 1, 0])
    acc = zero_shot_likelihood_accuracy(model, seqs, labels, n_classes=2)
    assert 0.0 <= acc <= 1.0


def test_zero_shot_multiclass_accuracy_in_unit_range():
    model = _tiny_model()
    seqs = ["ACGT", "TTTT", "GGGG", "CCCC"]
    labels = torch.tensor([0, 1, 2, 0])
    acc = zero_shot_likelihood_accuracy(model, seqs, labels, n_classes=3)
    assert 0.0 <= acc <= 1.0


def test_class_conditional_pairs_accuracy():
    model = _tiny_model()
    pairs = [("ACGT", "TTTT"), ("ACGT", "GGGG")]
    labels = torch.tensor([1, 1])
    acc = class_conditional_nll_accuracy(model, pairs, labels)
    assert 0.0 <= acc <= 1.0
