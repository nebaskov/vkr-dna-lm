from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn

from models.base import ParamLogMixin
from models.base import Tokenizer as BaseTokenizer
from models.common import apply_rope, precompute_rope_frequencies
from models.recursive.helpers import (
    NEG_INF,
    CausalConv1D,
    MergeOp,
    MergeOpMLP,
    MergeScore,
    SpanPositionalEncoding,
    compact_with_keep,
    ddp_forward_batch,
    ddp_windowed_batch,
)

DdpMode = Literal["hard_bce", "ste", "soft"]
MergeKind = Literal["linear", "mlp_hadamard"]

_VOCAB = {
    "<pad>": 0,
    "<unk>": 1,
    "<mask>": 2,
    "<bos>": 3,
    "A": 4,
    "C": 5,
    "G": 6,
    "T": 7,
    "N": 8,
}
_FIRST_BP_ID = 4
_MIN_MERGE_LEN = 2


@dataclass
class SpanState:
    embeddings: Tensor
    starts: Tensor
    ends: Tensor
    lengths: Tensor


class Tokenizer(nn.Module, ParamLogMixin, BaseTokenizer):
    def __init__(
        self,
        vocab_size: int = 9,
        d_tok: int = 64,
        d_s: int = 16,
        max_merge_ratio: float = 0.30,
        max_len: int = 512,
        target_tokens: int | None = None,
        use_windowed_ddp: bool = True,
        window_size: int = 512,
        gate_temperature: float = 1.0,
        ddp_mode: DdpMode = "ste",
        merge_kind: MergeKind = "linear",
        use_length_embed: bool = True,
        use_causal_conv: bool = True,
        max_levels_override: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        nn.Module.__init__(self)
        if d_tok % 2 != 0:
            raise ValueError(f"d_tok must be even, got {d_tok}")
        if gate_temperature <= 0.0:
            raise ValueError(f"gate_temperature must be > 0, got {gate_temperature}")
        if ddp_mode not in {"hard_bce", "ste", "soft"}:
            raise ValueError(f"ddp_mode must be one of 'hard_bce'/'ste'/'soft', got {ddp_mode!r}")
        if merge_kind not in {"linear", "mlp_hadamard"}:
            raise ValueError(
                f"merge_kind must be one of 'linear'/'mlp_hadamard', got {merge_kind!r}"
            )
        if max_levels_override is not None and max_levels_override <= 0:
            raise ValueError(f"max_levels_override must be > 0 when set, got {max_levels_override}")
        self.vocab = dict(_VOCAB)
        self.inverse = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = self.vocab["<pad>"]
        self.unk_token_id = self.vocab["<unk>"]
        self.mask_token_id = self.vocab["<mask>"]
        self.bos_token_id = self.vocab["<bos>"]
        self.encode_device = torch.device(device)

        self.vocab_size = vocab_size
        self.d_tok = d_tok
        self.max_merge_ratio = max_merge_ratio
        self.target_tokens = target_tokens if target_tokens is not None else max_len
        self.use_windowed_ddp = use_windowed_ddp
        self.window_size = window_size
        self.gate_temperature = gate_temperature
        self.ddp_mode: DdpMode = ddp_mode
        self.register_buffer("tau", torch.tensor(1.0))

        self.token_emb = nn.Embedding(vocab_size, d_tok, padding_idx=self.pad_token_id)
        self.register_buffer(
            "rope_freqs", precompute_rope_frequencies(d_tok, max_len=max_len), persistent=False
        )
        # Plan T2.2: optional local contextualizer (5-tap causal conv before
        # scoring); off cell tests whether the bp embedding alone suffices.
        self.use_causal_conv = use_causal_conv
        self.contextualizer: nn.Module = (
            CausalConv1D(d_tok, kernel_size=5) if use_causal_conv else nn.Identity()
        )
        self.score_fn = MergeScore(d_tok, d_s)
        # Plan T2.3: max_levels_override pins the merge-level cap independent
        # of `_num_levels(seq_len)`; lets us study under-/over-compression at
        # fixed target_tokens.
        self.max_levels_override = max_levels_override
        # Plan T1.3: legacy v1 spec used [x_i; x_{i+1}; x_i ⊙ x_{i+1}] -> MLP.
        # Current default is the simpler linear merge over [x_i; x_{i+1}].
        self.merge_kind: MergeKind = merge_kind
        self.merge_fn: nn.Module = MergeOp(d_tok) if merge_kind == "linear" else MergeOpMLP(d_tok)
        # Plan T2.1: gate the explicit span-length embedding; off cell tests
        # whether the backbone alone can recover the length signal from
        # starts/ends.
        self.use_length_embed = use_length_embed
        self.span_pe: nn.Module = (
            SpanPositionalEncoding(d_tok, max_len=max_len) if use_length_embed else nn.Identity()
        )
        self.w_up: nn.Linear | None = None

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, seq: str) -> Tensor:
        ids = [self.vocab.get(ch, self.unk_token_id) for ch in seq.upper()]
        return torch.tensor(ids, dtype=torch.long, device=self.encode_device)

    def decode(self, ids: Tensor) -> str:
        return "".join(self.inverse[int(i)] for i in ids if int(i) >= _FIRST_BP_ID)

    def save(self, path: str | Path) -> None:
        return None

    def load(self, path: str | Path) -> None:
        return None

    def _num_levels(self, seq_len: int) -> int:
        if seq_len <= self.target_tokens:
            return 0
        if self.max_levels_override is not None:
            return self.max_levels_override
        keep = 1.0 - self.max_merge_ratio
        return max(1, math.ceil(math.log(seq_len / self.target_tokens) / math.log(1.0 / keep)))

    def _rope_freqs_for(self, n: int, device: torch.device) -> Tensor:
        """Return RoPE freqs covering at least `n` positions; grow the cache lazily."""
        freqs = cast(Tensor, self.rope_freqs)
        if freqs.shape[0] < n:
            freqs = precompute_rope_frequencies(self.d_tok, max_len=n).to(device)
            self._buffers["rope_freqs"] = freqs
            return freqs
        return freqs.to(device)

    def _embed(self, ids: Tensor) -> Tensor:
        x = cast(Tensor, self.token_emb(ids))
        freqs = self._rope_freqs_for(x.shape[1], x.device)
        x = apply_rope(x, freqs)
        return cast(Tensor, x + self.contextualizer(x))

    def _hierarchy(
        self, x: Tensor, merge: bool, n_valid: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, list[Tensor], list[Tensor]]:
        b, n, _ = x.shape
        device = x.device
        starts = torch.arange(n, device=device).unsqueeze(0).expand(b, -1).contiguous()
        ends = starts.clone()
        # `eff_len` tracks real (non-padding) tokens per row; with no mask the
        # whole sequence is real.
        eff_len = (
            n_valid.to(device=device, dtype=torch.long)
            if n_valid is not None
            else torch.full((b,), n, dtype=torch.long, device=device)
        )

        all_selected: list[Tensor] = []
        all_scores: list[Tensor] = []

        if not merge or self._num_levels(n) == 0:
            return x, starts, ends, eff_len, all_selected, all_scores

        # C1: loop until the sequence is compressed to <= target_tokens instead
        # of a fixed level count, so `n_tokens <= target_tokens` is guaranteed
        # (the backbone's positional table cannot index beyond block_size).
        #
        # Plan T2.3: `max_levels_override`, when set, runs *exactly* that many
        # levels — disabling both the target-tokens early exit and the C1
        # post-loop check so cells can under-compress or over-compress on
        # purpose. Caller is responsible for sizing `max_len` to fit.
        override_levels = self.max_levels_override
        hard_cap = override_levels if override_levels is not None else self._num_levels(n) + 8
        for _ in range(hard_cap):
            n_cur = x.shape[1]
            if n_cur <= _MIN_MERGE_LEN:
                break
            if override_levels is None and n_cur <= self.target_tokens:
                break
            k_level = min(int(self.max_merge_ratio * n_cur), n_cur // 2)
            if k_level == 0:
                break

            tau = float(cast(Tensor, self.tau))  # CPU fallback: scalar buffer for scaling.
            scores = self.score_fn(x, tau=tau)

            arange = torch.arange(n_cur - 1, device=device).unsqueeze(0)
            valid_pair = arange < (eff_len - 1).unsqueeze(1)
            scores_for_ddp = scores.masked_fill(~valid_pair, NEG_INF)

            if self.use_windowed_ddp and n_cur > self.window_size:
                selected = ddp_windowed_batch(scores_for_ddp, k_level, self.window_size)
            else:
                selected = ddp_forward_batch(scores_for_ddp, k_level)
            # C2': the DP places a fixed pair count and may spill onto padding
            # pairs; drop those so padding never merges into real tokens.
            selected = selected & valid_pair

            all_selected.append(selected)
            all_scores.append(scores)

            # Dispatch on ddp_mode (plan T1.1):
            #   "hard_bce" — no gate, no STE; scorer trained only via aux BCE.
            #   "ste"      — current default; sigmoid gate with STE blend in MergeOp.
            #   "soft"     — sigmoid gate as continuous merge weight, no STE residual.
            if self.ddp_mode == "hard_bce":
                x = self.merge_fn(x, selected, gate=None)
            else:
                gate = torch.sigmoid(scores / self.gate_temperature)
                gate = gate.masked_fill(~valid_pair, 0.0)
                blend = "ste" if self.ddp_mode == "ste" else "soft"
                x = self.merge_fn(x, selected, gate=gate, blend=blend)

            sel_full = nn.functional.pad(selected, (0, 1), value=False)
            ends_shifted = nn.functional.pad(ends[:, 1:], (0, 1), value=0)
            chosen_end = torch.where(sel_full, ends_shifted, ends)
            keep_mask = nn.functional.pad(~selected, (1, 0), value=True)
            starts, _ = compact_with_keep(starts, keep_mask)
            ends, _ = compact_with_keep(chosen_end, keep_mask)
            eff_len = eff_len - selected.sum(dim=1)

        if override_levels is None and x.shape[1] > self.target_tokens:
            raise RuntimeError(
                f"recursive tokenizer did not compress {n} tokens to "
                f"<= target_tokens ({self.target_tokens}) within {hard_cap} levels "
                f"(got {x.shape[1]}); check seq_length / target_tokens / padding."
            )
        return x, starts, ends, eff_len, all_selected, all_scores

    def forward(
        self, ids: Tensor, merge: bool = True, attention_mask: Tensor | None = None
    ) -> dict[str, Any]:
        """Embed `ids` and merge into tokens.

        `attention_mask` (B, L) bool marks real base pairs so padding never
        merges into real tokens and `lengths` reports the real token count.
        """
        x = self._embed(ids)
        raw = x.clone()
        n_valid = attention_mask.sum(dim=1) if attention_mask is not None else None
        x, starts, ends, lengths, selected_list, scores_list = self._hierarchy(
            x, merge=merge, n_valid=n_valid
        )
        if self.use_length_embed:
            x = self.span_pe(x, starts, ends)
        out: dict[str, Any] = {
            "token_embeddings": x,
            "raw_embeddings": raw,
            "starts": starts,
            "ends": ends,
            "lengths": lengths,
            "selected": selected_list,
            "scores": scores_list,
            "spans": SpanState(embeddings=x, starts=starts, ends=ends, lengths=lengths),
        }
        if self.w_up is not None:
            out["token_embeddings"] = self.w_up(x)
        return out
