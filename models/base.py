from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import Tensor, nn


class ParamLogMixin:
    """Adds parameter-count and summary helpers to any `nn.Module`.

    Mixed in alongside `nn.Module` so concrete components get
    `num_params`, `summary`, and `log_summary` without duplication.
    """

    def num_params(self: nn.Module, trainable_only: bool = True) -> int:  # type: ignore[misc]
        """Return the total parameter count.

        Args:
            trainable_only: count only parameters with `requires_grad=True`.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def summary(self: nn.Module) -> str:  # type: ignore[misc]
        """Return a multi-line description with class name and `M`-formatted param count."""
        n = ParamLogMixin.num_params(self)
        return f"{self.__class__.__name__} ({n / 1e6:.2f}M params)\n{self}"

    def log_summary(self: nn.Module) -> None:  # type: ignore[misc]
        """Emit `summary()` to loguru at INFO level."""
        logger.info(ParamLogMixin.summary(self))


class Tokenizer(ABC):
    """Maps DNA strings to/from token-id tensors on the model's device.

    Concrete tokenizers with parameters also inherit `nn.Module` and
    `ParamLogMixin`. `mask_token_id` is mandatory because MLM is the
    default training objective.

    Attributes:
        pad_token_id: token id used for right-padding.
        mask_token_id: token id used for MLM `[MASK]`.
        bos_token_id: token id used as a beginning-of-sequence sentinel.
    """

    pad_token_id: int
    mask_token_id: int
    bos_token_id: int

    @abstractmethod
    def encode(self, seq: str) -> Tensor:
        """Encode a single sequence to a 1-D `long` tensor of token ids."""

    @abstractmethod
    def decode(self, ids: Tensor) -> str:
        """Decode a 1-D `long` tensor of token ids back to a DNA string."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the vocabulary size."""

    def fit(self, dataset: Any) -> None:
        """Fit the tokenizer on a corpus (no-op by default).

        Args:
            dataset: anything iterable over strings (used by BPE).
        """
        return None

    def save(self, path: str | Path) -> None:
        """Persist tokenizer state to `path`."""

    def load(self, path: str | Path) -> None:
        """Restore tokenizer state from `path`."""


class Backbone(nn.Module, ParamLogMixin, ABC):
    """Sequence representation core. Bidirectional by default for MLM.

    Causal masking is opt-in via the `attention_mask` argument so the
    same backbone can serve MLM and causal LM workloads.
    """

    @abstractmethod
    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Encode `x` of shape `(B, T, d_model)`.

        Args:
            x: input embeddings.
            attention_mask: bool tensor of shape `(B, T)` where `True`
                marks valid (non-padding) positions.

        Returns:
            Hidden states of the same shape as `x`.
        """


class Model(nn.Module, ParamLogMixin, ABC):
    """Composes a tokenizer, backbone, and LM head.

    Default training objective is masked language modeling: `labels`
    use `-100` for non-masked positions (HuggingFace convention).
    `info` may carry an `aux_loss` key consumed by the trainer.

    Attributes:
        tokenizer: tokenizer instance owned by this model.
    """

    tokenizer: Tokenizer

    @abstractmethod
    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
        """Run a forward pass.

        Args:
            input_ids: token ids of shape `(B, T)`.
            labels: target ids of shape `(B, T)` with `-100` masking
                non-loss positions. `None` for inference.

        Returns:
            A tuple `(logits, loss, info)`. `loss` is `None` when
            `labels` is `None`. `info` may include an `aux_loss` tensor.
        """

    @abstractmethod
    def collator(self, **kwargs: Any) -> Callable[[list[str]], dict[str, Tensor]]:
        """Return the collator that batches raw strings for this model.

        Args:
            **kwargs: forwarded to the underlying collator (e.g. `mask_prob`,
                `rc_aug_prob`). See `trainers.vanilla.collator.MLMCollator`.
        """

    @abstractmethod
    def token_logprobs(self, input_ids: Tensor, *, batch_size: int = 128) -> Tensor:
        """Per-token log-probability of the true token at each position of one sequence.

        Used for zero-shot likelihood scoring. For an MLM model this is the
        pseudo-log-likelihood `log P(x_i | x_{≠i})` (one masked forward per token,
        chunked by `batch_size`); for a causal model it is `log P(x_i | x_<i)`
        from a single pass, with index 0 set to 0.

        Args:
            input_ids: 1-D `long` tensor of token ids (a single sequence, no batch dim).
            batch_size: chunk size for the masked forward passes (ignored if causal).

        Returns:
            1-D float tensor of shape `(len(input_ids),)`.
        """

    @abstractmethod
    def embed_tokens(self, seq: str) -> Tensor:
        """Per-token contextual embeddings of `seq` — the backbone's hidden states.

        Used by embedding-probe evaluators (e.g. BEND). Mean-pool over dim 0 for a
        single sequence-level vector.

        Args:
            seq: a DNA string.

        Returns:
            2-D float tensor of shape `(L, d)` where `L` is the model's token count
            for `seq` (== `len(seq)` for char-level models, fewer after merging for
            the adaptive recursive tokenizer) and `d` the backbone width.
        """

    @property
    def device(self) -> torch.device:
        """Return the device of the first model parameter."""
        return next(self.parameters()).device

    def pool(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Return batched, gradient-flowing pooled features `(B, d_backbone)` for FT.

        Distinct from `embed_tokens` (single-seq, `@no_grad`, returns the full
        `(L, d)` matrix): `pool` is what `ClassifierHead` (and any FT trainer)
        runs against. Default raises — concrete models override.
        # Schiff 2024 -- Caduceus full FT classification head (schiff2024caduceus)
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement pool() for FT.")
