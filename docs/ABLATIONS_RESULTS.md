# Ablation Results — A1/A2/A5, T1.1/T1.3/T2.3 + downstream eval

Sibling of [`ABLATIONS.md`](ABLATIONS.md). Records actual run outputs.
BPN = val_loss / ln(2), per-bp cross-entropy (per-bp models); for the
BPE baseline BPN is renormalised by measured bp/token — see A2.

## A1 — λ_aux = 0 vs 0.5 (recursive, from scratch)

Question (per `ABLATIONS.md`): *with the STE merge gate (post-fix
`f6d9476`), does the BCE self-consistency aux loss still matter?*

### A1.0 — λ_aux = 0.0

- **run_id**: `2026-05-26_21-08-04_recursive_aux0__seed42`
- **config**: `+experiment=ablation_aux_loss_weight trainer.aux_loss_weight=0.0`
- **init**: from scratch (no `pretrained_init`)
- **model**: recursive, 38.76M params, 12L/16H/d=512, gate_temperature=1.0, STE
- **data**: CHM13, seq_length=8192, mask_prob=0.15
- **schedule**: 15000 iters, warmup 2000, cosine, lr=3e-4, bs=16
- **wall clock**: 22165 s ≈ 6.16 h (1 × H100)
- **best_val**: **1.2077** at iter 15000 (final) → **BPN = 1.742**
- **ppl**: 3.35

Eval curve (val_loss, monotonically improving):

| iter | val_loss | ppl |
|---|---|---|
| 2000 | 1.2386 | 3.45 |
| 5000 | 1.2270 | 3.41 |
| 8000 | 1.2204 | 3.39 |
| 10000 | 1.2153 | 3.37 |
| 12000 | 1.2108 | 3.36 |
| 15000 | **1.2077** | 3.35 |

### A1.5 — λ_aux = 0.5

- **run_id**: `2026-05-27_07-57-22_recursive_aux05__seed42`
- **config**: `+experiment=ablation_aux_loss_weight trainer.aux_loss_weight=0.5`
- **init**: from scratch
- **same model + data + schedule as A1.0**
- **wall clock**: 19907 s ≈ 5.53 h
- **best_val**: **1.2174** at iter 15000 → **BPN = 1.755**
- **ppl**: 3.38

### A1 verdict

| cell | iters | best_val | BPN | wall |
|---|---|---|---|---|
| **λ_aux = 0.0 (STE only)** | 15000 | **1.2077** | **1.742** | 6.16 h |
| λ_aux = 0.5 | 15000 | 1.2174 | 1.755 | 5.53 h |

## T1.3 — merge operator: linear vs MLP+Hadamard

Question (`ABLATIONS.md` T1.3): *does the simplified linear merge cost
quality vs. the legacy two-layer MLP with Hadamard product?*

- **linear cell** = A1.0 (`2026-05-26_21-08-04_recursive_aux0__seed42`):
  `MergeOp` = single `Linear(2·d_tok, d_tok)`.
- **mlp_hadamard cell**:
  - run_id: `2026-06-01_22-20-51_recursive_merge_mlp`
  - config: `+experiment=ablation_merge_kind`
    `+model.tokenizer.merge_kind=mlp_hadamard` → `MergeOpMLP` over
    `[x_i; x_{i+1}; x_i ⊙ x_{i+1}]`, two GELU layers.
  - **same as A1.0 otherwise**: aux=0, STE, bs16, lr3e-4, 15k, seed42,
    38.76M params (merge-op param delta is negligible vs the backbone).
  - wall clock: 20396.9 s ≈ **5.67 h**
  - **best_val 1.2174** at iter 15000 → **BPN 1.756**, ppl 3.38

| merge_kind | best_val | BPN | wall |
|---|---|---|---|
| **linear (A1.0 default)** | **1.2077** | **1.742** | 6.16 h |
| mlp_hadamard | 1.2174 | 1.756 | 5.67 h |

**Verdict: linear wins by 0.0097 val_loss (0.014 BPN).** The legacy
MLP+Hadamard merge — extra GELU layers and the elementwise term — does
**not** buy quality at this budget and slightly hurts. The simplified
linear merge is the right default. (Both cells run pure LM loss:
`aux_loss_weight=0`; the MLP path logs a non-zero monitored BCE aux
value but it is gated out of the backward — trainer.py:119.)

## T1.1 — backprop mode through discrete pair selection

Question (`ABLATIONS.md` T1.1, *the largest methodological claim of
Ch.3*): *what is the cost of the straight-through estimator vs. a soft
relaxation vs. the pre-revision BCE-only path?*

- **ste cell** = A1.0 (`2026-05-26_21-08-04_recursive_aux0__seed42`):
  forward = hard DP pick, backward through `sigmoid(scores)`. aux=0.
- **soft cell**: `2026-06-02_21-15-54_recursive_ddp_soft` —
  `+experiment=ablation_ddp_mode +model.tokenizer.ddp_mode=soft`,
  continuous sigmoid gate as merge weight, no STE residual. aux=0.
- **hard_bce cell**: `2026-06-03_...recursive_ddp_hardbce` —
  `+model.tokenizer.ddp_mode=hard_bce trainer.aux_loss_weight=0.5`. No
  gate; the **only** gradient into `MergeScore` is the BCE aux loss
  (`aux_loss_weight>0` is required for it to learn at all — pre-revision
  behaviour). All else matches A1.0 (bs16, lr3e-4, 15k, seed42).

| ddp_mode | best_val | BPN | wall |
|---|---|---|---|
| **ste (A1.0 default)** | **1.2077** | **1.742** | 6.16 h |
| soft | 1.2081 | 1.743 | 5.63 h |
| hard_bce (aux=0.5) | 1.2149 | 1.753 | 5.56 h |

**Verdict: STE defended.** `soft` matches `ste` to within 0.0004 val
(noise); `hard_bce` — the only path that reaches the scorer purely
through the BCE self-consistency loss — is worse by 0.0072 val (0.011
BPN). The result confirms the plan's prediction (`ste ≈ soft ≪
hard_bce`): once the LM cross-entropy can flow into `MergeScore` (via STE
or the soft gate), the discrete-topology BCE supervision is unnecessary
and slightly limiting. The cheaper STE remains the right default; soft
is a viable equal-cost alternative.

## T2.3 — recursion depth `L_max`

Question (`ABLATIONS.md` T2.3): *does shallower / deeper forced recursion
change behaviour at fixed `target_tokens`?*

`max_levels_override` forces *exactly* N merge levels, **bypassing the
`n_cur ≤ target_tokens` early exit**. Both cells use `max_len=4096`,
`target_tokens=1024` (`ablation_max_levels.yaml`). Effective compression
measured on 30×8192-bp chr8 windows with each trained tokenizer:

| cell | levels | mean N (per 8192 bp) | TR = L/N | best_val |
|---|---|---|---|---|
| levels3 | 3 | 2666 | 3.07 | 1.1696 |
| (natural ≈6 = A1.0) | ~6 | ~1024 | ~8 | 1.2077 |
| levels9 | 9 | 266 | 30.8 | 1.2250 |

**Verdict: `max_levels` acts as a compression knob, not a depth-quality
knob — and per-token loss is *not* comparable across the cells.** Forcing
3 levels under-merges (N 2666 ≫ the 1024 target), forcing 9 over-merges
(N 266 ≪ target). Per-token val_loss falls monotonically with finer
tokens (levels3 1.170) and rises with coarser tokens (levels9 1.225)
**by construction** — each token covers ~3 bp vs ~31 bp, so the masked-LM
target is trivially easier/harder, not better/worse. The natural depth
(early-exit at `target_tokens`, ≈6 levels, A1.0) sits between them at the
designed TR≈8. **Conclusion:** the early-exit depth selection is well
calibrated; forcing a fixed `L_max` only relocates the compression
operating point. A true depth-quality verdict needs a downstream-AUROC
eval at each depth (per-token MLM loss can't separate the two effects).

**Limitations of this cell.** (1) The matched-center `max_levels=6` cell
at `max_len=4096` was not run — A1.0 is the depth-≈6 reference but at
`max_len=1024`, so it is not a perfectly matched midpoint. (2) Downstream
eval at each depth is the missing piece for a quality claim.

**λ_aux = 0 wins by 0.0097 val_loss (0.013 BPN).** With the STE merge
gate in place (`f6d9476`), the LM cross-entropy delivers enough gradient
to `MergeScore` on its own. The BCE self-consistency aux loss is
**redundant** at this budget and slightly **hurts** convergence — likely
because it forces the scorer to match the discrete DP topology even
when the LM gradient would prefer a smoother score distribution.

Reference (pre-fix legacy ckpt for context, **not** a comparable A1
cell): `2026-05-22_15-43-01_recursive` — 50k iters at λ_aux=0.5 with no
STE → BPN ≈ 1.702. Trained 3.3× longer than the A1 cells and uses a
different gradient path; cannot be plotted on the same axis.

## A5 — char-Transformer baseline (from scratch)

Question: *does adaptive recursive tokenization beat fixed char-level on
the same corpus + parameter budget?*

- **run_id**: `2026-05-26_15-46-44_char_abl_char`
- **config**: `+experiment=ablation_char_baseline`
- **model**: char, **41.96M params**, 12L/16H/d=512, block_size=8192
- **data**: CHM13, seq_length=8192, mask_prob=0.15
- **schedule**: 15000 iters target, warmup 2000, lr=3e-4 (default), bs=16
- **wall clock**: 54530 s ≈ 15.15 h
- **early stop**: at iter 10000 (`early_stop_patience=5`, see eval below)
- **best_val**: **1.2739** at iter 5000 → **BPN = 1.838**

Eval curve (val_loss; flat-then-degrading — overfitting):

| iter | val_loss | ppl | note |
|---|---|---|---|
| 1000 | 1.2751 | 3.58 | first eval |
| 3000 | 1.2743 | 3.58 |  |
| 4000 | 1.2741 | 3.58 |  |
| 5000 | **1.2739** | 3.57 | **best** |
| 6000 | 1.2745 | 3.58 |  |
| 7000 | 1.3313 | 3.79 | val collapse begins |
| 10000 | 1.3531 | 3.87 | early-stop triggered |

The model plateaued around iter 3000 then val degraded past iter 6000 —
either overfitting or LR schedule miscalibration for char-level at this
budget. Worth a re-run with lower lr or higher dropout if char baseline
matters for the defense.

## A2 — BPE baseline (completed)

Question: *does adaptive recursive tokenization beat a fixed sub-word BPE
vocab at matched parameter + step budget on the same corpus?*

- **run_id**: `2026-06-01_08-18-37_bpe_abl_bpe`
- **config**: `+experiment=ablation_bpe_baseline` (CELL_TAG=abl_bpe)
- **model**: bpe, **42.48M params**, 12L/16H/d=512, block_size=8192,
  vocab=1024 (GENA-LM style, zvyaginGENALM2024)
- **tokenizer fit**: HF Rust BPE, `_FIT_MAX_SAMPLES=20000` cap → 117 s,
  no OOM. `tokenizer.json` saved at 08:20:36.
- **data**: CHM13, seq_length=8192, mask_prob=0.15
- **schedule**: 15000 iters, warmup 2000, cosine, lr=3e-4, bs=16
- **wall clock**: 8081.9 s ≈ **2.25 h** (1 × H100)
- **init** (iter 1000): val_loss=5.4147, ppl=224.69
- **best_val**: **5.1723** at iter 15000 (final), ppl=176.32

### A2 BPN — measured, not assumed

`val_loss` is per-**BPE-token** cross-entropy (nats), so it is **not**
directly comparable to the per-bp `val_loss` of recursive/char. Convert
to bits-per-nucleotide via the measured compression:

- bits/token = 5.1723 / ln 2 = **7.4621**
- bp/token = **4.178** (measured: encode chr8 2 Mbp in 8192-bp chunks,
  478 479 tokens / 1 998 848 bp — *not* the ~5 the config comment
  guessed)
- **BPN = 7.4621 / 4.178 = 1.786**

Caveat: BPE MLM masks whole tokens (~4 bp each) vs. per-bp masking for
char/recursive — same objective, coarser granularity. BPN normalises
both to bits/nucleotide, which is the comparable axis.

### A2 verdict

**BPE BPN 1.786 > recursive A1.0 BPN 1.742** — BPE loses by **0.044
BPN**. A fixed vocab=1024 sub-word segmentation has less inductive bias
for DNA than the adaptive recursive scorer, as predicted. BPE did train
2.7× faster wall-clock (2.25 h vs 6.16 h) thanks to the ~4.2× compressed
token axis, but the recursive tokenizer's ~8× compression buys both
speed *and* the lower BPN.

Code patches (in branch): `models/bpe/tokenizer.py` (HF Rust BPE,
`_FIT_MAX_SAMPLES=20000`), `models/bpe/model.py`
(`resize_token_embeddings`), `main.py` (resize after fit),
`tests/test_models_bpe.py`, `pyproject.toml` (`tokenizers>=0.23`).

## Head-to-head (val BPN)

| model | params | iters | aux | BPN |
|---|---|---|---|---|
| **recursive (A1.0, aux=0, STE)** | 38.76M | 15000 | 0.0 | **1.742** |
| recursive (A1.5, aux=0.5, STE) | 38.76M | 15000 | 0.5 | 1.755 |
| BPE (A2, vocab=1024) | 42.48M | 15000 | n/a | 1.786 |
| char (A5) | 41.96M | 5000 (best) / 10000 (stop) | n/a | 1.838 |

**Recursive wins the matched-budget tokenizer head-to-head**: it beats
BPE by 0.044 BPN and char by 0.096 BPN on the same corpus. Wall-clock:
recursive 6.16 h, BPE 2.25 h, char 15.15 h — BPE is fastest (4.2× token
compression) but the recursive tokenizer's ~8× compression delivers the
lowest BPN *and* a 2.5× speedup over char. BPN comparability note: BPE
val_loss is per-token and renormalised to bits/nucleotide via measured
bp/token = 4.178 (see A2 section); recursive/char are already per-bp.

## Downstream eval — A1.0 recursive ckpt (Defense Table)

Benchmark suite run on the A1.0 checkpoint
(`2026-05-26_21-08-04_recursive_aux0__seed42/checkpoints/best.pt`,
iter 15000) via `make eval-all MODEL=recursive RUN=…`. Caduceus-style
full-FT then test eval.

### NT-Benchmarks (done)

| task | metric | value |
|---|---|---|
| promoter_all | auroc | 0.642 |
| promoter_all | accuracy | 0.616 |
| enhancers | auroc | 0.548 |
| H3K4me3 | auroc | 0.751 |
| splice_sites_all | accuracy | 0.387 |

### Genomic Benchmarks (done)

| task | metric | value |
|---|---|---|
| human_nontata_promoters | auroc | 0.726 |
| human_enhancers_cohn | auroc | 0.631 |
| human_enhancers_ensembl | auroc | 0.521 |
| human_ocr_ensembl | auroc | 0.519 |
| human_ensembl_regulatory | accuracy | 0.377 |

### BEND (done)

| task | metric | value |
|---|---|---|
| chromatin_accessibility | auroc_macro | 0.664 |
| variant_effect/disease | auroc | 0.571 |
| histone_modification | auroc_macro | 0.515 |
| cpg_methylation | auroc_macro | 0.475 |
| gene_finding | mcc | 0.070 |
| enhancer_annotation | auprc | 0.014 |

gene_finding / enhancer_annotation are near-floor — long-range
structured tasks where a 15k-iter 38M MLM has little signal; expected at
this budget. chromatin_accessibility (0.664) and variant_effect (0.571)
carry the usable downstream signal.

### DART-Eval (done; task2 skipped, task5 partial)

run_id `eval_dart_recursive`, `evaluator.max_samples=2000`,
`task_names=[task1,task3,task4,task5]`. **task2_footprinting skipped**
(it ignores the motif-count cap → loops all 1443 motifs, ~23 h; two
prior uncapped attempts killed). ~2.2 h for the four kept tasks.

| task | metric | value |
|---|---|---|
| task1_motif_discovery | accuracy | 0.634 |
| task3_peak_classification | accuracy | 0.318 |
| task3_peak_classification | f1 | 0.289 |
| task4_chromatin_activity | pearson_mean | 0.416 |
| task4 (range across 5 cell lines) | pearson | 0.265–0.565 |
| task5_variant_effect/afr_caqtls | auroc | 0.549 |

task1 (motif discrimination) at 0.634 is the strongest signal; task4
chromatin activity tracks at ρ≈0.42 (best H1ESC 0.565). task3 peak
classification is weak (acc 0.318). task5 only the `afr_caqtls` subset
completed (auroc 0.549) — the rest **failed**:

> `PermissionError: /opt/benchmarks/dart_eval/synapse/refs/male.hg19.fa.fai`

pyfaidx tries to (re)build the `.fai` index next to the shared FASTA, but
`/opt/benchmarks` is read-only on this VM. **Fix** (for a full task5):
pre-build the `.fai` in a writable dir, or open the ref with
`Fasta(rebuild=False)` / `faidx --no-rebuild` in
`evaluators/dart_eval/tasks/task5_variant_effect.py`. Not blocking the
Defense Table — task1/3/4 + the afr_caqtls subset are recorded.

## A3 — biological boundary analysis (T3.1)

Span-length-by-region on chr8 (hg38), recursive A1.0 tokenizer, ENCODE
cCRE labels (encodeExpandedRegistry2024). 13.7M spans collected over
145 Mbp.

**Tooling fix landed this run.** `tools/span_analysis.py`'s
`label_span_by_overlap` rescanned all chr8 intervals (117k) from index 0
per span → O(spans × intervals) ≈ 8×10¹¹ ops/pass × 2 passes, projected
~40 h. Replaced with a per-chrom per-bp raster (`classify_spans` /
`_paint_chrom`, vectorised, exact max-overlap label) + `save_spans`/
`load_spans` npz cache so the 4 h GPU tokenisation pass runs only once.
Tests updated in `tests/test_span_analysis.py` (8 pass; ruff + mypy
clean). Post-fix the 13.7M-span labeling ran in **43 s** (was projected
~40 h).

### A3 result — mean span length by cCRE label (chr8, 13.71M spans)

| label | count | mean ℓ (bp) | median |
|---|---|---|---|
| PLS (promoter-like) | 54 296 | **9.92** | 7.0 |
| pELS (proximal enhancer) | 251 854 | 10.40 | 8.0 |
| CA-CTCF | 178 745 | 10.40 | 8.0 |
| CA-TF | 37 597 | 10.41 | 8.0 |
| CA-H3K4me3 | 112 246 | 10.41 | 8.0 |
| CA | 387 267 | 10.44 | 8.0 |
| dELS (distal enhancer) | 1 873 932 | 10.46 | 8.0 |
| TF | 109 173 | 10.65 | 8.0 |
| background | 10 641 414 | 10.61 | 8.0 |
| gene_body | 66 434 | 10.73 | 8.0 |

**Mann-Whitney U (PLS vs dELS), two-sided:** U = 4.859×10¹⁰,
**p = 1.88×10⁻⁷¹** (n_PLS=54 296, n_dELS=1 873 932). PLS spans are
significantly shorter than enhancer spans.

**Interpretation.** The shortening is real and concentrated in
**promoters (PLS)**: mean ℓ 9.92 bp and median 7 bp vs ~10.6 bp / 8 bp
for background — the adaptive tokenizer cuts finer over promoter
sequence, consistent with the T3.1 hypothesis (regulatory regions →
shorter spans). The effect is **small in magnitude** (~0.7 bp, ~7%) but
highly significant given n. Enhancers (dELS/pELS) and CTCF/TF-bound
regions sit at background length — the promoter signal does **not**
generalise to all regulatory classes at this checkpoint.

### T3.2 — span length vs phastCons conservation

Run on the same 13.71M chr8 spans (cached `spans.npz`, GPU pass skipped)
against the UCSC **phastCons 100-way hg38** bigWig
(siepelEvolutionarilyConservedElements2005), per-span mean conservation
vs span length, Spearman ρ. 13 305 663 spans had phastCons coverage.

| metric | value |
|---|---|
| Spearman ρ (mean phastCons vs span length) | **+0.143** |
| p-value | ≈ 0 (underflow; n = 13.31 M) |

**Result contradicts the plan's hypothesis** (`ABLATIONS.md` T3.2
expected ρ < 0 — "functionally constrained spans kept short"). Observed
ρ is **positive**: more-conserved sequence gets **longer** spans.
Interpretation: conservation tracks low local sequence entropy, and the
adaptive merge scorer compresses low-entropy sequence *more* (longer
tokens) — a compressibility effect, opposite in sign to the
function-implies-short-span intuition. This does **not** conflict with
T3.1: promoters (PLS) are a specific class with sharp signal boundaries
that the tokenizer cuts finer, whereas the genome-wide conservation
gradient is dominated by the compressibility effect. Magnitude is weak
(ρ 0.14); the tiny p is driven by the 13 M sample size. (No bootstrap CI
— `phastcons_spearman` returns point ρ + p.)

### T3.1-motif — span length inside JASPAR TF binding sites

Same 13.71M chr8 spans (cached) re-labelled against **JASPAR 2024** hg38
TFBS predictions (rauluseviciuteJASPAR2024). The full track is 177 GB
(~30 M hits per 5 Mb), so chr8 was streamed via `bigBedToBed` remote
range reads and thresholded at **score ≥ 500** → 2.75 M strong motif
sites → 1.69 M spans (12.3%) labelled `motif`, the rest `background`.

| label | count | mean span length (bp) | median |
|---|---|---|---|
| **motif (JASPAR ≥500)** | 1 693 268 | **9.78** | 8.0 |
| background | 12 019 690 | 10.69 | 8.0 |

**Mann-Whitney U (motif vs background), two-sided: p ≈ 0** (underflow;
U = 9.64×10¹², n_motif = 1.69 M). Motif spans are **0.91 bp shorter**
than background — the tokenizer cuts **finer over TF binding sites**.

**This is the clean confirmation of the T3.1 hypothesis** that the
conservation correlation (T3.2) muddied: at the *motif* granularity
(sharp, functional, information-dense elements) the adaptive tokenizer
shortens spans (9.78 bp), matching the PLS-promoter result (9.92 bp).
The earlier positive phastCons ρ reflects broad low-entropy conserved
*background*, not functional cores — the two findings are consistent once
the scale is separated. Motif source: JASPAR2024 hg38 bigBed via
`tools/bin/bigBedToBed`; intervals in
`outputs/data/jaspar/chr8_motifs_s500.tsv`; result in
`outputs/runs/<A1.0>/artifacts/motif_dist/span_analysis.json`.

## Source files

- A1.0 train log: `outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42/logs/train.log`
- A1.0 best.pt:   `outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42/checkpoints/best.pt`
- A1.5 train log: `outputs/runs/2026-05-27_07-57-22_recursive_aux05__seed42/logs/train.log`
- A1.5 best.pt:   `outputs/runs/2026-05-27_07-57-22_recursive_aux05__seed42/checkpoints/best.pt`
- A5 train log:   `outputs/runs/2026-05-26_15-46-44_char_abl_char/logs/train.log`
- A5 best.pt:     `outputs/runs/2026-05-26_15-46-44_char_abl_char/checkpoints/best.pt`
- T1.1 soft:      `outputs/runs/2026-06-02_21-15-54_recursive_ddp_soft/`
- T1.1 hard_bce:  `outputs/runs/2026-06-03_02-53-55_recursive_ddp_hardbce/`
- T2.3 levels3:   `outputs/runs/2026-06-03_08-28-16_recursive_levels3/`
- T2.3 levels9:   `outputs/runs/2026-06-03_13-22-40_recursive_levels9/`
- A2 train log:   `outputs/runs/2026-06-01_08-18-37_bpe_abl_bpe/logs/train.log`
- A2 best.pt:     `outputs/runs/2026-06-01_08-18-37_bpe_abl_bpe/checkpoints/best.pt`
- A2 tokenizer:   `outputs/runs/2026-06-01_08-18-37_bpe_abl_bpe/tokenizer.json`
- eval NT:        `outputs/runs/eval_2026-06-01_12-30-06_recursive_nt_benchmarks/eval_results.json`
- eval GB:        `outputs/runs/eval_2026-06-01_12-30-06_recursive_genomic_benchmarks/eval_results.json`
- A3 spans cache: `outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42/artifacts/span_dist/spans.npz`

Open items + how to resume → [`ABLATIONS_STATELESS_PLAN.md`](ABLATIONS_STATELESS_PLAN.md).

---

## Appendix — raw result JSONs (verbatim)

Full `eval_results.json` for every downstream benchmark + the A3 span
analysis, copied verbatim from `outputs/runs/<run_id>/`. All four
benchmark evals run on the A1.0 recursive checkpoint
(`2026-05-26_21-08-04_recursive_aux0__seed42/checkpoints/best.pt`, iter
15000).

### NT-Benchmarks — `eval_2026-06-01_12-30-06_recursive_nt_benchmarks`

```json
{
  "benchmark": "nt_benchmarks",
  "checkpoint": "outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42/checkpoints/best.pt",
  "error": null,
  "iter_num": 15000,
  "metrics": {
    "H3K4me3/accuracy": 0.6817010343074799,
    "H3K4me3/auroc": 0.7511358805399087,
    "enhancers/accuracy": 0.5399999916553497,
    "enhancers/auroc": 0.5483859486936286,
    "promoter_all/accuracy": 0.6155303120613098,
    "promoter_all/auroc": 0.6419832797673707,
    "splice_sites_all/accuracy": 0.3873333333333333
  },
  "model": "recursive",
  "run_id": "eval_2026-06-01_12-30-06_recursive_nt_benchmarks",
  "timestamp": "2026-06-01T12:31:55+00:00"
}
```

### Genomic Benchmarks — `eval_2026-06-01_12-30-06_recursive_genomic_benchmarks`

```json
{
  "benchmark": "genomic_benchmarks",
  "checkpoint": "outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42/checkpoints/best.pt",
  "error": null,
  "iter_num": 15000,
  "metrics": {
    "human_enhancers_cohn/accuracy": 0.588514655828476,
    "human_enhancers_cohn/auroc": 0.6310513265912516,
    "human_enhancers_ensembl/accuracy": 0.518856942653656,
    "human_enhancers_ensembl/auroc": 0.5214102682932195,
    "human_ensembl_regulatory/accuracy": 0.3767435413165145,
    "human_nontata_promoters/accuracy": 0.6762231588363647,
    "human_nontata_promoters/auroc": 0.7256569498912935,
    "human_ocr_ensembl/accuracy": 0.5113584399223328,
    "human_ocr_ensembl/auroc": 0.519176028796069
  },
  "model": "recursive",
  "run_id": "eval_2026-06-01_12-30-06_recursive_genomic_benchmarks",
  "timestamp": "2026-06-01T12:47:50+00:00"
}
```

### BEND — `eval_2026-06-01_12-30-06_recursive_bend`

```json
{
  "benchmark": "bend",
  "checkpoint": "outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42/checkpoints/best.pt",
  "error": null,
  "iter_num": 15000,
  "metrics": {
    "chromatin_accessibility/auroc_macro": 0.6639474424627941,
    "cpg_methylation/auroc_macro": 0.4748664251442724,
    "enhancer_annotation/auprc": 0.013690280315687798,
    "gene_finding/mcc": 0.07048359760051964,
    "histone_modification/auroc_macro": 0.5150653099575974,
    "variant_effect/disease/auroc": 0.5709170373385275
  },
  "model": "recursive",
  "run_id": "eval_2026-06-01_12-30-06_recursive_bend",
  "timestamp": "2026-06-01T17:37:12+00:00"
}
```

### DART-Eval — `eval_dart_recursive` (task2 skipped, task5 partial)

```json
{
  "benchmark": "dart_eval",
  "checkpoint": "outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42/checkpoints/best.pt",
  "error": null,
  "iter_num": 15000,
  "metrics": {
    "task1_motif_discovery/accuracy": 0.634,
    "task1_motif_discovery/mean_logratio": 0.004317344963550567,
    "task3_peak_classification/accuracy": 0.318,
    "task3_peak_classification/f1": 0.28887358453611506,
    "task4_chromatin_activity/GM12878/pearson": 0.39705062839834915,
    "task4_chromatin_activity/H1ESC/pearson": 0.5648199265807956,
    "task4_chromatin_activity/HEPG2/pearson": 0.35885306688951935,
    "task4_chromatin_activity/IMR90/pearson": 0.2653570376838162,
    "task4_chromatin_activity/K562/pearson": 0.4937712058771988,
    "task4_chromatin_activity/pearson_mean": 0.4159703730859358
  },
  "model": "recursive",
  "run_id": "eval_dart_recursive",
  "timestamp": "2026-06-03T21:35:46+00:00"
}
```

`task5_variant_effect` is absent from `metrics` above — only the
`afr_caqtls` subset completed (auroc 0.549, auprc 0.0855) before a
`PermissionError` on `/opt/benchmarks/dart_eval/synapse/refs/male.hg19.fa.fai`
(read-only shared dir, pyfaidx `.fai` rebuild). The evaluator dropped the
failed task from the JSON.

### A3 span analysis (T3.1) — `…_recursive_aux0__seed42/artifacts/span_dist/span_analysis.json`

```json
{
  "n_spans": 13712958,
  "window": 8192,
  "t3_1_length_by_label": {
    "background": { "count": 10641414.0, "mean": 10.614100814045953, "median": 8.0, "std": 8.449907616070924 },
    "CA-CTCF":    { "count": 178745.0,   "mean": 10.402802875604912, "median": 8.0, "std": 8.32286191562811 },
    "CA":         { "count": 387267.0,   "mean": 10.439965191973496, "median": 8.0, "std": 8.388438468301748 },
    "CA-H3K4me3": { "count": 112246.0,   "mean": 10.411239598738485, "median": 8.0, "std": 8.469699233606258 },
    "TF":         { "count": 109173.0,   "mean": 10.650811097982102, "median": 8.0, "std": 8.6034806172165 },
    "pELS":       { "count": 251854.0,   "mean": 10.402185393124588, "median": 8.0, "std": 8.347469237380983 },
    "dELS":       { "count": 1873932.0,  "mean": 10.45916073795634,  "median": 8.0, "std": 8.384280143683926 },
    "PLS":        { "count": 54296.0,    "mean": 9.92041771032857,   "median": 7.0, "std": 8.331584478876758 },
    "CA-TF":      { "count": 37597.0,    "mean": 10.409660345240312, "median": 8.0, "std": 8.41362683122482 },
    "gene_body":  { "count": 66434.0,    "mean": 10.733133636391004, "median": 8.0, "std": 8.493010294641445 }
  },
  "t3_1_mannwhitney": {
    "label_a": "PLS",
    "label_b": "dELS",
    "n_a": 54296,
    "n_b": 1873932,
    "U": 48592203105.0,
    "p_value": 1.8783441395092725e-71
  },
  "t3_2_phastcons_spearman": {
    "n": 13305663.0,
    "rho": 0.14325385336622842,
    "p_value": 0.0
  }
}
```

phastCons source: UCSC `hg38.phastCons100way.bw` (5.89 GB) at
`outputs/data/conservation/`. ρ = +0.143 (positive — see T3.2 above,
contradicts the predicted ρ < 0).

### A3 motif analysis (T3.1-motif) — `…_recursive_aux0__seed42/artifacts/motif_dist/span_analysis.json`

Same 13.71M chr8 spans relabelled against JASPAR 2024 hg38 TFBS
(score ≥ 500). `label_a=motif`, `label_b=background`.

```json
{
  "n_spans": 13712958,
  "window": 8192,
  "t3_1_length_by_label": {
    "background": {
      "count": 12019690.0,
      "mean": 10.690071041765636,
      "median": 8.0,
      "std": 8.528790053773557
    },
    "motif": {
      "count": 1693268.0,
      "mean": 9.776508503083978,
      "median": 8.0,
      "std": 7.708309155689995
    }
  },
  "t3_1_mannwhitney": {
    "label_a": "motif",
    "label_b": "background",
    "n_a": 1693268,
    "n_b": 12019690,
    "U": 9643724713768.0,
    "p_value": 0.0
  }
}
```

JASPAR source: `JASPAR2024.bb` (hg38, 177 GB) via `tools/bin/bigBedToBed`
remote range read on chr8, thresholded score ≥ 500 →
`outputs/data/jaspar/chr8_motifs_s500.tsv` (2.75 M sites). Motif spans
mean 9.78 bp vs background 10.69 (p ≈ 0) — finer tokenization over TF
binding sites (see T3.1-motif above).
