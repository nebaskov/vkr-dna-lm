# Recursive model — 2026-05-21 revision

A code review of `models/recursive/` (tokenizer, helpers, model, backbone,
decoder) found one throughput catastrophe, two correctness bugs, a fragile
decoder, and dead code. This note records what was wrong, what changed, and
why. All changes are behaviour-preserving except where stated; `make check`
passes (ruff + mypy strict + pytest).

## TL;DR

| Tag | Problem | Fix | Risk |
|---|---|---|---|
| **STE** | merge scorer got *no* gradient (selection is discrete + `@torch.no_grad`) | straight-through estimator on the merge gate | forward bit-identical |
| **T1** | ~19 min / training iteration | vectorised the DP merge selection | bit-identical result, ~265× faster |
| **C1** | no guarantee `n_tokens ≤ block_size` → silent backbone crash | merge loop runs until target + clear `RuntimeError` | — |
| **C2′** | finetune `pool` averaged in `<pad>` tokens | padding-aware tokenizer / backbone / pool | finetune-only |
| **H2** | co-span masked bp distinguished only by an implicit RoPE phase | decoder redesign: offset embedding + neighbour blend | new decoder params |
| **B5/B6** | dead `beta` buffer/params; double weight-init | removed | — |

**Checkpoint compatibility:** the H2 decoder redesign and the `beta` removal
change the `state_dict`. Checkpoints from before this revision (e.g.
`2026-05-16_15-24-36_recursive`) **will not load** — a fresh pretraining run is
required.

---

## STE — training the merge scorer

The tokenizer compresses base pairs by merging adjacent token pairs over
several levels. `MergeScore` ranks pairs; a dynamic program picks the
non-overlapping top-`k`. That selection is discrete and the DP runs under
`@torch.no_grad()` with `scores.detach()`, so the **only** gradient path into
`MergeScore` was an auxiliary loss whose weight defaulted to `0.0` — the scorer
was never trained (its aux loss sat pinned at `ln 2 = 0.6931`).

**Fix** ([helpers.py](helpers.py) `MergeOp`, [tokenizer.py](tokenizer.py)
`_hierarchy`): a straight-through estimator. The merge value blend is

```
g = selected (hard 0/1)  +  gate_soft  −  gate_soft.detach()
chosen = g · merged_pair + (1 − g) · x
```

where `gate_soft = sigmoid(scores / gate_temperature)`. Forward value equals
the hard DP selection (bit-identical to before); the backward pass flows
through `gate_soft → scores → MergeScore`, so the LM cross-entropy trains the
scorer directly. The aux loss (`trainer.aux_loss_weight`) is now an optional
self-consistency regulariser and may stay at 0. Reference:
`bengio2013estimating`.

This is a *self-consistency* gradient — it makes the scorer agree with the LM
loss, but the discrete selection itself is still non-differentiable. A fully
LM-driven selection would need the DP made differentiable; not done here.

---

## T1 — the DP rewrite (the ~12 min/iter bug)

### Diagnosis

GPU micro-benchmarks: a tokenizer forward with **no** merging (L ≤ 1024) is
~6–17 ms, the 12-layer backbone is ~100 ms — but a single `ddp_forward_batch`
call on **256 pairs took 12 seconds**, scaling linearly. The DP was a Python
`for` loop over the sequence axis (`for i in range(2, m+2)`) plus a traceback
that did a CUDA sync (`bool(active.any())`) every step. A full forward+backward
over the 6 merge levels of an L=8192 sequence was then **measured at 19 min** —
the whole per-iteration cost.

### The DP

`ddp_forward_batch(scores, k_max)` picks **exactly** `min(k_max, m)`
non-overlapping adjacent pairs maximising the score sum. `h[i][k]` = best sum
using exactly `k` non-adjacent pairs among pairs `{0 … i-2}`:

```
h[i][k] = max( h[i-1][k],  h[i-2][k-1] + s[i-2] )
```

### The vectorisation

The key identity: for a fixed `k`, unrolling the recurrence gives

```
h[i][k] = max over j ≤ i of ( h[j-2][k-1] + s[j-2] )
```

i.e. **each count layer is a single cumulative max** over the sequence axis.
So the forward pass is `k_target` `cummax` scans instead of `m` Python steps.

The traceback jumps **take-to-take**: precompute `prev_take[i][k]` = the
largest `i' ≤ i` whose DP decision is "take" (itself one `cummax` over a
position tensor), then the walk is `k_target` gather/scatter steps with **no
per-step sync and no data-dependent indexing**. An `alive` mask handles the
infeasible case (`k_max` larger than what fits non-adjacent).

The result is **bit-identical** to the textbook DP — same `≥` tie-breaking;
`test_ddp_matches_bruteforce_optimum` checks the selection against exhaustive
search (exactly-k, non-adjacent, optimal sum).

### Measured speed-up

| Op | before | after | speed-up |
|---|---|---|---|
| `ddp_forward_batch`, 256 pairs | 12.0 s | 35 ms | ~340× |
| tokenizer forward, L=8192 (6 levels) | 19.0 min | 3.3 s | ~345× |
| **full fwd+bwd, L=8192, batch 4** | **19.4 min** | **4.4 s** | **~265×** |

All figures measured on the same GPU — the "before" full-pass cost is a real
measurement, not an extrapolation. The DP still dominates the step (~3.3 s of
4.4 s). Further gains are possible
— batch the 8 merge windows into one call, fuse the scan — but are no longer
blocking.

---

## C1 — compression guarantee

The number of merge levels was a fixed `_num_levels(seq_len)` count. Nothing
guaranteed the output `n_tokens ≤ target_tokens`, and `target_tokens` equals
the backbone `block_size` (zero head-room) — an overshoot indexes the
positional table out of range and crashes obscurely.

**Fix** ([tokenizer.py](tokenizer.py) `_hierarchy`): the merge loop now runs
**until** `n_cur ≤ target_tokens` (with a generous hard cap), and raises a
clear `RuntimeError` if it cannot — instead of a silent backbone crash.

---

## C2′ — padding-aware finetuning

The finetune collator pads variable-length sequences and builds an
`attention_mask` — which was threaded into `Model.pool` and then **ignored**.
The tokenizer merged `<pad>` tokens as if real, the backbone attended over
them, and `pool` averaged them into the embedding. (Pretraining is unaffected:
its input is a uniform 8192 bp, so no padding ever exists.)

**Fix:**
- `Tokenizer.forward` accepts `attention_mask`; `_hierarchy` starts `eff_len`
  from the real bp count and masks `selected` to the valid region, so padding
  never merges into real tokens and `lengths` reports the real token count.
- `Model.pool` builds a token-level mask from `lengths`, passes it to the
  backbone, and does a masked mean.

Note: with the current configs (`target_tokens` 1024 ≥ finetune
`max_seq_length` 512/1024) the tokenizer does **not merge during finetuning** —
finetuning runs a plain transformer over base pairs.

---

## H2 — decoder redesign

The decoder reconstructs per-bp logits from a span-level context `ctx`. Two
masked base pairs inside the *same* merged token received an identical `ctx`
and identical query embedding — they were distinguished **only** by the RoPE
phase leaking through the raw-embedding skip. Fragile and undocumented.

**Fix** ([decoder.py](decoder.py)): each bp now gets

- an explicit **intra-span offset embedding** (its position within its token),
- a **neighbour-blended context** — an offset-weighted convex mix of the
  previous / own / next span states, so intra-span context varies per bp
  instead of being constant.

`test_decoder_distinguishes_co_span_positions` asserts co-span bp get different
logits with the skip zeroed.

---

## B5 / B6 — cleanup

- **B5**: removed the dead `beta` / `beta0` buffer, constructor argument, and
  unused `ddp_*` parameter.
- **B6**: dropped the redundant `init_transformer_weights` call in
  `Backbone.__init__` — the owning `Model` already initialises the whole tree.

---

## Known remaining items (not addressed)

From the review, lower-severity and left open:

- **B2** windowed DP can't merge across the 1024-window grid; token boundaries
  are partly grid artifacts.
- **B3** tokenization is mask-dependent — the same sequence merges differently
  per batch and at inference.
- **B4** three overlapping positional signals (RoPE on input embeddings,
  backbone `wpe`, span-length PE).
- **B7** `w_up` is monkey-patched onto the tokenizer by `Model`.
- Further DP speed-ups (window batching, fused scan).
- A differentiable (not just self-consistent) merge selection.

---

## Verification

`make check` clean: ruff format, ruff check, mypy strict (114 files), 211
pytest tests. New tests: STE gradient + forward-equivalence, DP brute-force
optimality, padding-aware `pool` / `lengths`, co-span decoder disambiguation,
compression guarantee.
