# Ablations — Coding-Agent Plan

This file translates the thesis ablation plan (Chapter 3,
`tmp/thesis/vkr-masters/chapter3.tex` — `sec:ablations-plan`) into
actionable work for the coding agent. It is the source of truth for
**what needs to be added**, **where in the code**, and **how to wire
the corresponding `configs/experiment/<name>.yaml` +
`configs/sweeps/<name>.yaml` pair**.

For doctrine (plug-and-play, GPU-only, `_target_`, tests, citations)
see `AGENTS.md`. For the existing sweep machinery see
`tools/sweep.py` and `make sweep NAME=<manifest>`.

## Conventions

- One ablation = one `configs/experiment/ablation_<name>.yaml`
  baseline + one `configs/sweeps/<name>.yaml` manifest. Follow the
  style of `ablation_target_tokens.yaml` and
  `sweeps/target_tokens.yaml`: short top comment, `defaults:` block
  with `override /model: recursive`, the single varied field pinned
  to its baseline value.
- All new knobs land in the `Tokenizer.__init__` or
  `Decoder.__init__` signature of `models/recursive/`. No `if cfg.*`
  branching outside the package; Hydra resolves the value into the
  constructor via the model YAML.
- All new architectural variants subclass an existing ABC and are
  selectable by `_target_` or by a `Literal[...]` argument with a
  dispatch table inside the package (no isinstance branching outside
  it).
- Every new knob needs a test in `tests/test_models_recursive_*.py`
  exercising the non-default value on a tiny synthetic input.
- Every new paper-borrowed concept needs a `references.bib` entry and
  an inline `# Author Year -- short title (bibkey)` comment at the
  use site. See AGENTS.md §16.
- Budget for each ablation cell: **15 000 iters** at `batch=64`,
  `seq=8192` — matches the thesis-stated reduced budget
  `1.5 × 10⁴`. Reproduce winners on the full `5 × 10⁴` budget.
- All cells log to MLflow with a `tag=ablation:<name>` so they roll
  up cleanly in `make report`.

## Headline metrics (apply to every cell)

- `val/loss` — primary, MLM cross-entropy on chr9.
- `val/bpn = val/loss / ln 2` — derived, reported alongside.
- `eval/promoter_all/auroc` — fast downstream signal
  (NT-Benchmarks, full FT, 3 epochs).
- `eval/nontata_promoters/auroc` — fast downstream signal (GB).
- `eval/splice_sites_all/mcc` — motif-probe signal (NT-Benchmarks).
- Compression: `tokenizer/tr = N/L` and recursion depth at
  `seq_len = 8192`.

A cell is "kept" if it does not regress `val/loss` by more than
`+0.02 BPN` *and* keeps at least one promoter AUROC within
`-0.01` of baseline; otherwise the alternative is rejected.

---

## Status of existing infra

These ablations already have `experiment` baseline + `sweeps`
manifest wired and can be run today with `make sweep NAME=<x>`:

| Name | What varies | Code knob (exists) |
|---|---|---|
| `target_tokens` | `tokenizer.target_tokens ∈ {256,512,1024,2048}` | `Tokenizer.target_tokens` |
| `d_tok` | model preset `{recursive_small, recursive, recursive_large}` (pairs `d_tok` with `d_backbone` for equal budget) | model YAML swap |
| `max_merge_ratio` | `tokenizer.max_merge_ratio ∈ {0.15,0.30,0.50}` | `Tokenizer.max_merge_ratio` |
| `masking` | `collator.mask_prob ∈ {0.10,0.15,0.30}` | `MLMCollator.mask_prob` |
| `rc_context` | `collator.rc_aug_prob × model.max_len` cross | `MLMCollator.rc_aug_prob` |

Do not re-implement these; reuse them.

---

## Tier 1 — principled (architecture decisions)

Each Tier-1 ablation answers a "could we have made a different
architectural choice" question and is required to defend the thesis.
Order is by priority: ddp first, merge-op second, decoder third.

### T1.1 — Backprop strategy through discrete pair selection

**Question.** What is the cost of replacing hard DP + BCE supervision
with a fully differentiable surrogate?

**New knob.** `Tokenizer.ddp_mode: Literal["hard_bce", "ste", "soft"]`,
default `"hard_bce"` (current behaviour).

**Code changes.**
- `models/recursive/helpers.py` — add two new selector functions next
  to `ddp_windowed_batch`:
  - `ddp_ste_batch(scores, k)` — straight-through estimator: forward
    pass uses argmax/topk over the hard DP, backward replaces the
    one-hot with the sigmoid of `scores`. Cite
    `# Bengio 2013 -- Estimating gradients via STE (bengioEstimatingPropagatingGradients2013)`.
  - `ddp_soft_batch(scores, k)` — log-semiring relaxation of Viterbi
    DP (soft-DP). Cite
    `# Mensch & Blondel 2018 -- Differentiable DP (menschDifferentiableDynamicProgramming2018)`.
- `models/recursive/tokenizer.py` — branch inside `_hierarchy` on
  `self.ddp_mode` and drop the BCE auxiliary loss for `ste`/`soft`
  (no hard targets to supervise against).

**Configs.**
- `configs/experiment/ablation_ddp_mode.yaml` — baseline pins
  `tokenizer.ddp_mode: hard_bce`.
- `configs/sweeps/ddp_mode.yaml` — axis
  `model.tokenizer.ddp_mode: [hard_bce, ste, soft]`.

**Tests.** `tests/test_models_recursive_tokenizer.py::test_ddp_modes`
runs one forward+backward per mode on a 4×16 toy batch, asserts the
gradient w.r.t. `score_fn` parameters is non-zero in all three
modes.

**Citation note.** Both bibkeys already exist in `references.bib`.

### T1.2 — Window size for windowed DP

**Question.** What is the cost (in BPN and downstream AUROC) of
windowing the DP versus the global pass?

**New knob.** None (uses existing `Tokenizer.window_size`).

**Configs.**
- `configs/experiment/ablation_window_size.yaml` — baseline pins
  `tokenizer.window_size: 1024`,
  `tokenizer.use_windowed_ddp: true`.
- `configs/sweeps/window_size.yaml` — axis
  `model.tokenizer.window_size: [256, 512, 1024]` plus one cell
  with `model.tokenizer.use_windowed_ddp: false` (global DP) at
  the same `seq=8192` for the head-to-head.

**Tests.** Add `test_windowed_vs_global_equivalence` — at
`window_size >= seq_len`, the windowed selector must match global
output (or at least produce the same set of merged pairs); run on a
deterministic toy batch.

### T1.3 — Merge operator: linear vs Hadamard-MLP

**Question.** Does the simplified linear merge cost downstream
quality compared to the original two-layer MLP with Hadamard
product?

**New knob.** `Tokenizer.merge_kind: Literal["linear", "mlp_hadamard"]`,
default `"linear"`.

**Code changes.**
- `models/recursive/helpers.py` — add `MergeOpMLP(d_tok)` next to
  `MergeOp`: input `[x_i; x_{i+1}; x_i ⊙ x_{i+1}]`, two GELU
  layers, output `d_tok`. Cite the older spec inline as
  `# v1 spec (legacy MLP+Hadamard merge)` — no external paper.
- `models/recursive/tokenizer.py` — dispatch on `merge_kind` in
  `__init__` to pick `self.merge_fn`.

**Configs.**
- `configs/experiment/ablation_merge_kind.yaml` — pins
  `tokenizer.merge_kind: linear`.
- `configs/sweeps/merge_kind.yaml` — axis
  `model.tokenizer.merge_kind: [linear, mlp_hadamard]`.

**Tests.** `test_merge_kind` runs one forward through both
operators on the same input, asserts output shape matches and
parameter counts differ in the expected direction
(`mlp_hadamard` > `linear`).

### T1.4 — Decoder: per-bp vs full cross-attention

**Question.** Does the cheap per-bp decoder (gather + sum of three
contributions) cost enough downstream quality to justify the
$O(L^2 d_{\text{tok}})$ full cross-attention alternative?

**New knob.** `Decoder.kind: Literal["per_bp", "cross_attn"]`,
default `"per_bp"`.

**Code changes.**
- Move the current `Decoder` body into `_PerBpDecoder` (private
  class in `models/recursive/decoder.py`).
- Add `_CrossAttnDecoder` — single multi-head cross-attention layer
  with the bp-axis as queries and the span-axis as keys/values.
  No need for stacked layers; one block is enough for the
  ablation.
- Top-level `Decoder.__init__` dispatches on `kind`.

**Configs.**
- `configs/experiment/ablation_decoder_kind.yaml` — pins
  `model.decoder.kind: per_bp` (need to expose decoder under the
  model YAML as a nested `_target_`; if it is currently constructed
  inside `Model.__init__`, lift it to a Hydra-instantiated
  sub-component).
- `configs/sweeps/decoder_kind.yaml` — axis
  `model.decoder.kind: [per_bp, cross_attn]`.

**Tests.** `test_decoder_kinds` — both decoders accept the same
inputs and produce `(B, L, d_backbone)` outputs; cross-attn variant
has ≥ 2× the parameter count of `per_bp`.

---

## Tier 2 — secondary (component-local ablations)

Lower priority than Tier 1; expected effect is local (single-digit
percent on the headline metrics). Run as one combined sweep when
Tier 1 is closed.

### T2.1 — Length embedding on/off

**New knob.** `Tokenizer.use_length_embed: bool = True`.

**Code.** Already present as `SpanPositionalEncoding`; gate its
addition in `_hierarchy` (or in the `w_up` path) on the flag.

**Configs.**
- `configs/experiment/ablation_length_embed.yaml`
- `configs/sweeps/length_embed.yaml`:
  `model.tokenizer.use_length_embed: [true, false]`.

### T2.2 — Local contextualizer (CausalConv1D) on/off

**New knob.** `Tokenizer.use_causal_conv: bool = True`.

**Code.** Replace `self.contextualizer` with `nn.Identity()` when
the flag is false.

**Configs.**
- `configs/experiment/ablation_causal_conv.yaml`
- `configs/sweeps/causal_conv.yaml`:
  `model.tokenizer.use_causal_conv: [true, false]`.

### T2.3 — Recursion depth `L_max`

**Question.** Does shallower or deeper recursion change downstream
behaviour at a fixed `target_tokens`?

**New knob.** `Tokenizer.max_levels_override: int | None = None` —
when not None, replaces the value computed by `_num_levels`.

**Configs.**
- `configs/experiment/ablation_max_levels.yaml` — pins
  `tokenizer.max_levels_override: 6`.
- `configs/sweeps/max_levels.yaml`:
  `model.tokenizer.max_levels_override: [3, 6, 9]`.

Note that varying `L_max` independently of `target_tokens` means
some cells will under-compress or over-compress versus the target;
log both effective `N` and `TR` for each cell so the analysis can
separate the depth effect from the compression effect.

---

## Tier 3 — biological interpretation (post-hoc, no training)

Not a training sweep — a notebook/script that consumes the best
checkpoint and produces the plots/tables called out in
`chapter3.tex` `sec:ablations-plan`. Goes under
`notebooks/biology/` (create dir) plus a CLI in
`tools/span_analysis.py`.

### T3.1 — Span-length distribution by region type

Inputs:
- `CKPT` — path to a trained recursive checkpoint.
- GENCODE GTF (frankishGENCODE2019) — exon vs. intron labels per
  bp on chr8.
- ENCODE cCREs (encodeExpandedRegistry2024) — promoter / enhancer /
  CTCF labels per bp on chr8.
- JASPAR 2024 (rauluseviciuteJASPAR2024) — motif occurrences on
  chr8.

Output: violin plots of `ℓ_j` conditioned on region label, plus
a table of `mean(ℓ_j)` per region. Save plots to
`outputs/runs/<run_id>/artifacts/span_dist/`.

Hypothesis to test: span length in regulatory regions and motifs is
significantly shorter than in intronic background (Mann–Whitney U,
two-sided, α=0.01).

### T3.2 — Spearman ρ between span length and conservation

Inputs: above plus phastCons 100-way bigWig
(siepelEvolutionarilyConservedElements2005).

Output: per-span scatter of `(mean phastCons over span, ℓ_j)` and
Spearman ρ with bootstrap CI. Expect ρ < 0 (functionally constrained
spans are kept short).

---

## Execution order

1. Land T1.1 (ddp_mode). This unlocks the largest single
   methodological claim of Chapter 3 and is the longest-running
   change.
2. In parallel: T1.2 (window_size) — pure config work, no new code.
3. T1.3 (merge_kind) and T1.4 (decoder.kind) — straightforward
   architectural variants, write the alternative class, dispatch,
   one test each.
4. Tier 2 — single sweep over a small grid covering T2.1–T2.3.
5. Tier 3 — runs once on the **winning** Tier-1 configuration, not
   per cell.

For each tier, the gate before moving on:
- `make check` clean (ruff, mypy strict, pytest with coverage).
- New `configs/sweeps/<name>.yaml` runs `make sweep NAME=<name>
  ARGS=--dry-run` cleanly.
- One short note in `report/results_*.md` summarising the sweep
  result (kept or rejected, with the headline-metric delta vs.
  baseline).

## What to update in the thesis after each ablation

After a sweep lands, edit `tmp/thesis/vkr-masters/chapter3.tex`:
- The relevant paragraph in `sec:ablations-plan` gets converted
  from "запланирована" to a one-sentence result with the metric
  delta.
- The cell goes into a sweep table in `sec:summary` (extend
  `tab:headline` or add a `tab:ablations` block).
- Update the `Ограничения` paragraph in `sec:limitations` to drop
  the closed item.

Do not delete the ablation description from chapter 3 — the plan
itself is part of the methodology and stays as the rationale for
the run.
