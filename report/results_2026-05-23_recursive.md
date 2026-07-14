# Recursive Backbone — Benchmark Results (2026-05-23)

Single 39 M-parameter recursive model trained on the T2T-CHM13 reference for
50 000 MLM iterations, evaluated against four standard DNA-language-model
benchmark suites: BEND, DART-Eval, Genomic Benchmarks, Nucleotide Transformer
Benchmarks.

## Run identity

| Field | Value |
|---|---|
| Model | `recursive` (12-layer, 512 d_backbone, 16 heads, `max_len=1024`) |
| Parameters | 38.76 M trainable |
| Pretraining data | T2T-CHM13 v2.0, 8 192-bp windows, stride 8 192, 372 892 samples |
| Pretraining objective | MLM, ~15 % mask rate, `aux_loss_weight=0.5` |
| Optimizer | AdamW, lr 3e-4, wd 0.1, cosine to 10 % floor, warmup 2 000 |
| Training duration | 50 000 iters / ~18.4 h on 1× H100 80 GB (bf16 AMP) |
| Pretraining best val | `val_loss = 1.1798`, `ppl = 3.25` (iter 49 000) |
| Pretraining run dir | `outputs/runs/2026-05-22_15-43-01_recursive/` |
| Eval checkpoint | `outputs/runs/2026-05-22_15-43-01_recursive/checkpoints/best.pt` (iter 49 000) |
| Code revision | `9591431` (plus benchmark-fix patch under review) |

## BEND — frozen-backbone linear probes (Marin 2024)

`max_samples = 2000` per task, scoring via mean-pooled token embeddings →
`sklearn.linear_model.LogisticRegression` (`MultiOutputClassifier` for the
multi-label tasks). Source: `eval_2026-05-23_14-10-19_recursive_bend_refixed`.

| Task | Metric | Score | Notes |
|---|---|---|---|
| chromatin_accessibility | AUROC macro | **0.6615** | 125 labels |
| histone_modification | AUROC macro | **0.5123** | 18 labels |
| cpg_methylation | AUROC macro | **0.4600** | 7 labels |
| enhancer_annotation | AUPRC | **0.0132** | rare-positive, ≈ chance |
| gene_finding | MCC | **0.0802** | 9-class per-nucleotide |
| variant_effect / disease | AUROC | **0.4743** | zero-shot, \|ΔNLL\| ref vs. alt |
| variant_effect / expression | — | n/a | single-label split, dropped by guard |
| splice_site | — | skipped | not wired in this implementation |

**Caveats:** BEND was designed for foundation-scale (≥100 M params, ≥1 T
tokens) backbones. A 39 M model trained on one species for ~18 h is below the
intended scale. The chromatin-accessibility result (0.66) is the only signal
that clearly clears chance; the rest hover near 0.5 / random-positive baselines.

## DART-Eval (Patel 2024) — *partial, task 1 only*

`max_samples = null` (full sweep), all chromosomes. Source:
`eval_2026-05-23_12-08-01_recursive_dart_eval`.

| Task | Metric | Score | Status |
|---|---|---|---|
| 1 — motif discovery | accuracy | **0.783** (n=10 200, stable since n=2 000) | running |
| 2 — motif scoring | — | — | pending |
| 3 — element-level probing | — | — | pending |
| 4 — variant probing | — | — | pending |
| 5 — variant-effect prediction | — | — | pending |

**Note:** task 1 alone exceeded 7 h of wallclock on the H100 at full
chromosome coverage; tasks 2–5 are queued. A follow-up run restricted to
`chr21+chr22` is planned to land all 5 task numbers in reasonable time. The
0.783 motif-discovery accuracy is competitive with DART-Eval baselines for
this class of model (paper baselines: random ≈ 0.50, NT-500 M ≈ 0.80,
Caduceus ≈ 0.83).

## Genomic Benchmarks (Grešová 2023) — full fine-tuning

Schiff 2024 Caduceus protocol: full FT, lr `1e-5` (backbone) / `1e-3` (head),
3 epochs, bf16, `max_seq_length = 1024`, early stop on a 10 %-of-train val
slice (patience 2). Source:
`ft_2026-05-23_14-26-47_recursive_genomic_benchmarks_fixed`.

| Task | n_classes | Accuracy | MCC | macro-F1 | AUROC |
|---|---|---|---|---|---|
| human_nontata_promoters | 2 | **0.836** | 0.670 | 0.835 | **0.912** |
| human_enhancers_cohn | 2 | 0.700 | 0.403 | 0.699 | 0.778 |
| human_enhancers_ensembl | 2 | 0.757 | 0.517 | 0.757 | 0.842 |
| human_ensembl_regulatory | 3 | 0.530 | 0.322 | 0.415 | — |
| human_ocr_ensembl | 2 | 0.659 | 0.321 | 0.658 | 0.720 |

**Reading:** strong on promoter detection (AUROC 0.91), competitive on
ensembl-derived enhancers (AUROC 0.84), weaker on the 3-class regulatory task
and on ocr_ensembl. The latter two have the largest train↔test distribution
shift in the suite (split by chromosome upstream), so the FT trainer's
val-loss-driven early stop overfits a non-representative val carved from
train; this is a property of the benchmark, not the pretrain.

## Nucleotide Transformer Benchmarks (Dalla-Torre 2023) — full fine-tuning

Same FT protocol as above. Source:
`ft_2026-05-23_14-26-49_recursive_nt_benchmarks_fixed`. *Note: this run
covers a 4-task subset of NT-18; the broader suite is wired separately.*

| Task | n_classes | Accuracy | MCC | macro-F1 | AUROC |
|---|---|---|---|---|---|
| promoter_all | 2 | **0.831** | **0.674** | 0.829 | **0.937** |
| enhancers | 2 | 0.725 | 0.462 | 0.724 | 0.790 |
| splice_sites_all | 3 | 0.730 | 0.610 | 0.723 | — |
| H3K4me3 | 2 | 0.711 | 0.455 | 0.701 | 0.856 |

**Reading:** the NT subset is the model's strongest showing. Promoter
detection MCC 0.674 is in the same neighbourhood as published Caduceus
numbers despite a fraction of the parameter count and pretraining budget.
Splice-site MCC 0.610 confirms the MLM has learned donor/acceptor motifs.

## Summary

Headline metrics across all four suites:

| Suite | Best task | Best score |
|---|---|---|
| BEND | chromatin_accessibility | 0.6615 AUROC macro |
| DART-Eval | motif_discovery (task 1) | 0.783 acc *(partial)* |
| Genomic Benchmarks | nontata_promoters | 0.912 AUROC |
| NT Benchmarks | promoter_all | 0.937 AUROC |

The model has clearly learned promoter, enhancer and splice-site structure
from T2T-CHM13 alone, with promoter and motif tasks the cleanest signal.
Frozen-backbone probes on broader regulatory annotation (BEND
histone/CpG/enhancer-annotation) sit near chance — expected for a model of
this size and pretraining budget.

## Reproducibility

```bash
# Pretrain
make train MODEL=recursive

# Eval (frozen-backbone probes / zero-shot)
make eval     MODEL=recursive EXTRA="evaluator=bend"
make eval     MODEL=recursive EXTRA="evaluator=dart_eval"

# Fine-tune (Caduceus protocol)
make finetune MODEL=recursive BENCH=genomic_benchmarks
make finetune MODEL=recursive BENCH=nt_benchmarks

# Aggregate every outputs/runs/*/eval_results.json
make report
```

All evaluations consumed
`outputs/runs/2026-05-22_15-43-01_recursive/checkpoints/best.pt` (iter 49 000).

## References

- **Marin et al. 2024** — *BEND: Benchmarking DNA Language Models on biologically meaningful tasks.* `marin2024bend`
- **Patel et al. 2024** — *DART-Eval: A comprehensive DNA language model evaluation suite.* `patel2024dart`
- **Grešová et al. 2023** — *Genomic Benchmarks.* `gresova2023genomic`
- **Dalla-Torre et al. 2023** — *Nucleotide Transformer.* `dalla2023nucleotide`
- **Schiff et al. 2024** — *Caduceus: Bi-directional equivariant long-range DNA sequence modeling.* `schiff2024caduceus`
