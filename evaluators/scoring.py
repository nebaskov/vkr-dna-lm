from __future__ import annotations

from typing import cast

import torch
from models.base import Model
from torch import Tensor


# Patel 2024 -- DART-Eval zero-shot likelihood scoring (patel2024dart).
@torch.no_grad()
def per_token_nll(model: Model, seq: str) -> Tensor:
    """Return scalar mean negative-log-likelihood of `seq` under `model` (MLM)."""
    ids = model.tokenizer.encode(seq).to(model.device).unsqueeze(0)
    labels = ids.clone()
    _, loss, _ = model(ids, labels=labels)
    if loss is None:
        raise RuntimeError("Model returned no loss")
    return cast(Tensor, loss)


# Patel 2024 -- DART-Eval masked per-position likelihood scoring (patel2024dart).
@torch.no_grad()
def masked_pseudo_nll(model: Model, seq: str, *, batch_size: int = 128) -> float:
    """Mean negative pseudo-log-likelihood of `seq`: `-(1/T) Σ log P(x_i | context)`.

    Uses `model.token_logprobs`, i.e. proper masked per-position scoring for MLMs
    (the upstream DART-Eval protocol) rather than the trivial `per_token_nll`, which
    a bidirectional model can drive to ~0 by copying its input.
    """
    ids = model.tokenizer.encode(seq).to(model.device)
    return float(-model.token_logprobs(ids, batch_size=batch_size).mean())


@torch.no_grad()
def zero_shot_likelihood_accuracy(
    model: Model,
    sequences: list[str],
    labels: Tensor,
    n_classes: int,
) -> float:
    """Direction-invariant accuracy from per-sequence NLL (binary or multi-class).

    Splits the NLL distribution at its global median and reports `max(acc, 1-acc)`,
    so the sign of the signal (positives more likely vs less likely under the
    model) doesn't matter — a meaningful score always lands ≥ 0.5. The previous
    implementation thresholded on the *positives'* median and could not exceed
    0.75 even for a perfect model, and went sub-0.5 on any anti-correlated NLL
    direction; `evaluators.zero_shot_likelihood_metrics` is the preferred entry
    point (returns AUROC alongside).
    """
    return float(zero_shot_likelihood_metrics(model, sequences, labels, n_classes)["accuracy"])


@torch.no_grad()
def zero_shot_likelihood_metrics(
    model: Model,
    sequences: list[str],
    labels: Tensor,
    n_classes: int,
    *,
    scoring: str = "single",
    batch_size: int = 128,
) -> dict[str, float]:
    """Zero-shot classification metrics from per-sequence NLL.

    `scoring="single"` is one `per_token_nll` per seq — fast, but a bidirectional
    MLM copies its input so the signal collapses. `scoring="masked"` is proper
    masked per-position pseudo-LL (`masked_pseudo_nll`), `~T/batch_size` forwards
    per seq. Returns `{accuracy, auroc}` for binary tasks (AUROC = `max(raw,
    1-raw)`, direction-invariant), `{accuracy}` for multi-class.
    """
    # CPU fallback: final-metric numpy / sklearn interop is allow-listed (AGENTS.md).
    if scoring == "masked":
        nlls = torch.tensor(
            [masked_pseudo_nll(model, s, batch_size=batch_size) for s in sequences],
            device=model.device,
        )
    elif scoring == "single":
        nlls = torch.stack([per_token_nll(model, s) for s in sequences])
    else:
        raise ValueError(f"unknown scoring: {scoring!r} (expected 'single' or 'masked')")
    if n_classes == 2:
        med = nlls.median()
        raw = float((nlls < med).long().to(labels.device).eq(labels).float().mean())
        acc = max(raw, 1.0 - raw)
        from sklearn.metrics import roc_auc_score

        scores = (-nlls).detach().cpu().numpy()  # higher score = more "positive-like"
        raw_auc = float(roc_auc_score(labels.detach().cpu().numpy(), scores))
        return {"accuracy": acc, "auroc": max(raw_auc, 1.0 - raw_auc)}
    class_meds = torch.stack(
        [
            nlls[labels == c].median() if (labels == c).any() else nlls.mean()
            for c in range(n_classes)
        ]
    )
    diffs = (nlls.unsqueeze(1) - class_meds.unsqueeze(0)).abs()
    preds = diffs.argmin(dim=1)
    correct = (preds.to(labels.device) == labels).sum()
    return {"accuracy": float(correct) / max(int(labels.numel()), 1)}


@torch.no_grad()
def class_conditional_nll_accuracy(
    model: Model,
    pairs: list[tuple[str, str]],
    labels: Tensor,
) -> float:
    """Score paired (positive, negative) sequences; predict class with lower NLL.

    For benchmarks where the discriminative signal is between two sequence
    variants per example (DART-Eval Tier A pattern). `pairs[i]` is
    `(positive_variant, negative_variant)`; `labels[i]` is 1 if the model
    should prefer the positive variant.
    """
    nll_pos = torch.stack([per_token_nll(model, p) for p, _ in pairs])
    nll_neg = torch.stack([per_token_nll(model, n) for _, n in pairs])
    preds = (nll_pos < nll_neg).long()
    correct = (preds.to(labels.device) == labels).sum()
    return float(correct) / max(int(labels.numel()), 1)
