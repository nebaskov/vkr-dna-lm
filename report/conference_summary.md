# Adaptive Recursive Tokenization for DNA Language Models

**One-line claim.** A 38.76 M-parameter MLM with a recursive gated-merging
tokenizer trained on a single reference genome reaches Caduceus-scale
promoter AUROC and beats matched-budget BPE and char-level baselines on
per-nucleotide cross-entropy.

## Method

- **Tokenizer.** Pair-score MLP → STE-relaxed Viterbi DP selects top-k
  adjacent pairs → linear merge → recursion (~6 levels at `L=8192` →
  `target_tokens=1024`). Decoupled `d_tok=64` vs. `d_backbone=512`.
- **Backbone.** Standard pre-norm Transformer, 12 layers, 16 heads,
  d=512, flash attention, RoPE.
- **Decoder.** Per-bp head with three contributions (span context,
  query-position embedding, residual from raw nucleotide embeddings).
- **Objective.** BERT-style MLM, 15 % masking with 80–10–10 corruption.

## Setup

- **Pretraining corpus.** T2T-CHM13 v2.0 (no chrY). Splits follow
  HyenaDNA: chr8 test, chr9 val, rest train. Window `L=8192`, stride
  8192, RC-augmentation prob 0.5.
- **Optimisation.** AdamW (β=0.9/0.95, wd=0.1), peak lr `3e-4`, 2 000
  warmup steps, cosine to 10 % floor, gradient clip 1.0, bf16, 1× H100.
- **Full pretrain.** `5 × 10⁴` iterations, batch 64 → `≈ 2.6 × 10¹⁰`
  nucleotides processed, ~18.4 h wall-clock.

## Headline result 1 — tokenizer head-to-head

Matched parameter budget, matched corpus, matched
`1.5 × 10⁴` iterations. BPN is bits-per-nucleotide on chr9
(`val_loss / ln 2`). BPE BPN is renormalised by the measured 4.178
bp/token compression so that all three rows live on the same per-bp
axis.

| Tokenizer | Params | BPN ↓ | Wall, h |
|---|---:|---:|---:|
| **Adaptive (ours), λ_aux = 0** | 38.76 M | **1.742** | 6.16 |
| Adaptive (ours), λ_aux = 0.5    | 38.76 M | 1.755 | 5.53 |
| BPE, \|V\|=1024                 | 42.48 M | 1.786 | 2.25 |
| char-level                      | 41.96 M | 1.838 | 15.15 |

Adaptive recursive merging beats BPE by **0.044 BPN** and char-level by
**0.096 BPN** at matched parameter and step budget on the same corpus.

## Headline result 2 — downstream, full fine-tuning

Caduceus protocol: backbone lr `1e-5`, head lr `1e-3`, AdamW, 3 epochs,
bf16, max length 1024 bp, early stop on a 10 %-of-train val slice. Same
single checkpoint (50 k-iter pretrain) across all rows.

| Suite | Task | Metric | Score |
|---|---|---|---:|
| NT-Benchmarks      | promoter_all              | AUROC | **0.939** |
| NT-Benchmarks      | promoter_all              | MCC   | 0.729 |
| Genomic Benchmarks | human_nontata_promoters   | AUROC | **0.920** |
| NT-Benchmarks      | splice_sites_all          | MCC   | 0.696 |
| DART-Eval task 1   | motif discovery (no FT)   | Acc   | 0.771 |
| NT-Benchmarks      | H3K4me3                   | AUROC | 0.870 |
| BEND (linear probe)| chromatin_accessibility   | AUROC | 0.664 |

For reference, DART-Eval reports random ≈ 0.50, NT-500 M ≈ 0.80,
Caduceus ≈ 0.83 on the task 1 motif probe.

## Headline result 3 — BCE auxiliary loss is redundant under STE

| λ_aux | BPN ↓ |
|---:|---:|
| 0.0 | **1.742** |
| 0.5 | 1.755 |

With a straight-through estimator on the pair selector, the LM gradient
already reaches the score MLP through the average over selected pairs;
explicit BCE supervision of the DP topology adds nothing and slightly
hurts. The final pretrain runs with `λ_aux = 0`.

## What the comparison controls for

- **Parameter budget.** All four tokenizer variants are within 10 % of
  each other (38.76–42.48 M); difference is the embedding table size and
  the recursive merge modules, not the backbone.
- **Corpus.** Same T2T-CHM13 split, same window length, same masking
  protocol, same RC augmentation, same optimiser schedule.
- **Compute.** Same number of optimiser steps; BPE is faster only
  because token compression shrinks the sequence axis.

## What the comparison does *not* control for

- Pretrain budget is `~2.6 × 10¹⁰` nucleotides — `10⁻²–10⁻³` of the
  budget used by Nucleotide Transformer 500 M and Caduceus. Absolute
  AUROC numbers should be read against that scale, not as a foundation
  model comparison.
- BPE masking is per-token (~4 bp each) versus per-bp masking for
  adaptive / char. BPN normalises both to bits/nucleotide, which is the
  axis used for the comparison.

## Take-away

Adaptive recursive tokenization is competitive with BPE and clearly
ahead of char-level on per-nucleotide likelihood at equal budgets,
while remaining competitive on downstream promoter and motif tasks at a
fraction of the parameter count and pretraining budget of published DNA
foundation models. The STE gate makes auxiliary discrete-DP supervision
unnecessary.

## References

- Nguyen et al. 2024 — *HyenaDNA: Long-range genomic sequence
  modeling.* (data split)
- Sennrich et al. 2016 — *Neural Machine Translation of Rare Words with
  Subword Units.* (BPE baseline)
- Bengio et al. 2013 — *Estimating or propagating gradients through
  stochastic neurons.* (STE)
- Schiff et al. 2024 — *Caduceus: bi-directional equivariant long-range
  DNA sequence modeling.* (fine-tuning protocol)
- Dalla-Torre et al. 2023 — *Nucleotide Transformer.* (NT-Benchmarks)
- Grešová et al. 2023 — *Genomic Benchmarks.*
- Marin et al. 2024 — *BEND.*
- Patel et al. 2024 — *DART-Eval.*
- Nurgaliev et al. 2022 — *T2T-CHM13.*
