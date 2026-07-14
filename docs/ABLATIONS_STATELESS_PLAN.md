# Ablations — Stateless Continuation Plan

Companion to [`ABLATIONS.md`](ABLATIONS.md) (the original Tier 1–4 plan)
and [`ABLATIONS_RESULTS.md`](ABLATIONS_RESULTS.md) (what's been measured).

Intent: every artefact below is reproducible from a clean checkout +
S3-backed weights. No reliance on `~/dna_llm/outputs/` being warm on a
particular VM.

## S3 layout

Bucket: `s3://glm`
Endpoint: `https://storage.eu-north1.nebius.cloud`
Region: `eu-north1`

```
s3://glm/
├── benchmarks/         # frozen benchmark source data (mirror of /opt/benchmarks/)
└── checkpoints/
    └── nishirokiy/
        └── outputs/
            ├── data/   # CHM13 FASTA + derived annotations TSV
            ├── runs/   # every train / eval / ft run dir (logs, configs, *.pt)
            └── mlflow/ # sqlite + artifacts
```

### Access modes

**Inside Nebius Jobs** — bucket is FUSE-mounted at `/mnt/glm` by
`entrypoint.sh` (via `mount-s3`). No `aws s3 cp/sync` needed inside the
container; reference files directly:

```
/mnt/glm/checkpoints/nishirokiy/outputs/data/chm13/chm13v2.0_noY.fa
/mnt/glm/checkpoints/nishirokiy/outputs/runs/<run_id>/checkpoints/best.pt
```

Hydra overrides for an in-Jobs run:

```
data.data_dir=/mnt/glm/checkpoints/nishirokiy/outputs/data/chm13
+pretrained_init=/mnt/glm/checkpoints/nishirokiy/outputs/runs/<run_id>/checkpoints/best.pt
```

mount-s3 is read-only by default. To write new artefacts from inside a
Job, either:
- write to a local scratch dir under `${root:outputs/runs/...}` and let
  `entrypoint.sh`'s post-run hook upload to S3, OR
- pass `--allow-overwrite --allow-delete` to mount-s3 in
  `entrypoint.sh` if the container needs in-place writes.

**Outside Jobs (VM with `aws` CLI)** — use the CLI for explicit
push/pull. Slower than mount-s3 for small files but works without FUSE:

```
# push
aws s3 sync /home/nishirokiy/dna_llm/outputs \
  s3://glm/checkpoints/nishirokiy/outputs/ \
  --endpoint-url https://storage.eu-north1.nebius.cloud --size-only

# pull
aws s3 sync s3://glm/checkpoints/nishirokiy/outputs/ \
  /home/nishirokiy/dna_llm/outputs \
  --endpoint-url https://storage.eu-north1.nebius.cloud --size-only
```

`--size-only` keeps incremental syncs cheap (skips byte-equal files).

## Already-shipped artefacts

The May 2026 ablation campaign produced these reusable checkpoints
(all on S3 after the sync above):

| run_id | role | params | best_val | BPN |
|---|---|---|---|---|
| `2026-05-22_15-43-01_recursive` | pre-fix legacy main (aux=0.5, no STE, 50k iters) | 38.76M | 1.1798 | 1.702 |
| `2026-05-24_00-16-00_recursive_warm` | post-fix warm-restart (aux=0.5, STE, 50k iters) | 38.76M | 1.1476 | 1.656 |
| `2026-05-26_21-08-04_recursive_aux0__seed42` | A1.0 (aux=0, STE, 15k iters from scratch) | 38.76M | 1.2077 | **1.742** |
| `2026-05-27_07-57-22_recursive_aux05__seed42` | A1.5 (aux=0.5, STE, 15k iters from scratch) | 38.76M | 1.2174 | 1.755 |
| `2026-05-26_15-46-44_char_abl_char` | A5 char baseline (early-stop at 10k) | 41.96M | 1.2739 | 1.838 |

Eval / finetune dirs already on disk (and on S3 after the sync) for the
two 50k-iter ckpts: NT, BEND, DART-Eval, Genomic Benchmarks.

## Open items, ordered by defensibility-per-hour

### 1. A2 — BPE baseline  (high priority, blocker for Defense Table)

State: tokenizer rewritten, smoke tested; full run not launched in this
session. Command (any GPU):

```
cd <repo>
CELL_TAG=abl_bpe uv run python main.py +experiment=ablation_bpe_baseline
```

Wall: ~5–6 h on one H100 (tokenizer fit ~2 min, then 15k MLM iters).
Output: `outputs/runs/<date>_bpe_abl_bpe/checkpoints/best.pt`.

Expected: BPN > 1.74 (worse than recursive A1.0) — a vocab=1024 BPE has
less inductive bias for DNA than the adaptive scorer, and our cap on the
fit corpus (`_FIT_MAX_SAMPLES = 20000`) trades a bit of coverage for
bounded memory.

### 2. A4 — `ddp_mode` sweep  (methodological defense)

Already wired in repo. Three cells:

```
for mode in ste soft hard_bce; do
  extra=""
  [ "$mode" = "hard_bce" ] && extra="trainer.aux_loss_weight=0.5"
  CELL_TAG=ddp_${mode} uv run python main.py \
    +experiment=ablation_ddp_mode \
    model.tokenizer.ddp_mode=$mode $extra
done
```

3 × 15k iters ≈ 18 h serial on one H100, or 3 cells × 1 Nebius Job in
parallel (≈ 6 h wall) — `tools/sweep.py submit ddp_mode`.

Compare BPN across {ste (A1.0), soft, hard_bce}. Expect ste ≈ soft ≪
hard_bce; if so, the STE choice is defended.

### 3. Eval A1.0 ckpt against benchmark suite  (feeds Defense Table)

```
make eval-all MODEL=recursive RUN=2026-05-26_21-08-04_recursive_aux0__seed42
```

Runs NT, BEND, DART-Eval, Genomic Benchmarks in parallel tmux. Outputs:
`outputs/runs/{eval,ft}_<date>_recursive_*_/eval_results.json`.

### 4. A3 — biological boundary analysis  (cheap, inference-only)

Prereqs ready:
- annotations TSV: `outputs/data/annotations/spans_annotations.tsv`
  (2.35M intervals: ENCODE cCREs + BEND gene_finding transcripts)
- hg38 FASTA: `/opt/benchmarks/bend/data/genomes/GRCh38.primary_assembly.genome.fa`

Note: annotations are hg38 coords. Model trained on CHM13 generalises at
sequence level — feed hg38 FASTA so span coords align with annotations.

Command:

```
uv run python tools/span_analysis.py \
  --run outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42 \
  --fasta /opt/benchmarks/bend/data/genomes/GRCh38.primary_assembly.genome.fa \
  --annotations outputs/data/annotations/spans_annotations.tsv \
  --label_pair PLS dELS \
  --out outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42/artifacts/span_dist/
```

No phastCons / JASPAR data on VM → skip T3.2 conservation correlation
and motif-edge analysis. T3.1 (length-by-label + Mann–Whitney) only.

### 5. (Optional) A5 char baseline re-run with overfit mitigation

The current A5 result is best at iter 5000 then degrades — likely
overfitting at the chosen lr / dropout. If a tighter char baseline is
required for the defense:

```
CELL_TAG=abl_char_lo_lr uv run python main.py \
  +experiment=ablation_char_baseline \
  trainer.learning_rate=1e-4 \
  model.dropout=0.2
```

Otherwise leave it: the current 1.838 BPN already cleanly loses to
recursive 1.742.

## Code patches landed in this branch (for downstream context)

- `models/bpe/tokenizer.py` — HF tokenizers Rust BPE; fit corpus capped
  at `_FIT_MAX_SAMPLES = 20000` to bound RAM.
- `models/bpe/model.py` — `resize_token_embeddings(new_vocab)` so embed
  + lm_head expand to match the post-fit vocab.
- `main.py:46-49` — calls `resize_token_embeddings` after
  `tokenizer.fit(dataset)` when present.
- `tests/test_models_bpe.py` — dropped two tests tied to the removed
  pure-Python `merges` attribute; covers fit / encode / save+load on the
  HF backend.
- `pyproject.toml` — `tokenizers>=0.23` added.
- `configs/experiment/ablation_bpe_baseline.yaml` — new (A2).
- `configs/experiment/ablation_char_baseline.yaml` — new (A5).
- `outputs/data/annotations/spans_annotations.tsv` — new combined
  cCRE + gene_body annotation set (built outside the repo, present in
  S3 sync).

## Resume recipes

### A. Clean VM (own GPU, `aws` CLI)

```
# 1. clone + runtime
git clone <repo>; cd <repo>; git checkout abl
make install
make doctor                                          # sanity-check uv/gpu/tmux

# 2. pull artefacts
aws s3 sync s3://glm/checkpoints/nishirokiy/outputs/ \
  outputs/ \
  --endpoint-url https://storage.eu-north1.nebius.cloud --size-only

# 3. resume — A2 BPE first
CELL_TAG=abl_bpe uv run python main.py +experiment=ablation_bpe_baseline

# 4. push back when done
aws s3 sync outputs/ s3://glm/checkpoints/nishirokiy/outputs/ \
  --endpoint-url https://storage.eu-north1.nebius.cloud --size-only
```

### B. Nebius Job (FUSE-mounted `/mnt/glm`)

Submit via `tools/sweep.py` or `make sweep NAME=<manifest>` — the
container's `entrypoint.sh` already mounts `s3://glm/` at `/mnt/glm`.
For a one-off job, point Hydra at the mounted paths:

```
CELL_TAG=abl_bpe uv run python main.py \
  +experiment=ablation_bpe_baseline \
  data.data_dir=/mnt/glm/checkpoints/nishirokiy/outputs/data/chm13
```

Outputs land under `outputs/runs/<run_id>/` inside the container; the
job's wrapper script is responsible for syncing them back to
`s3://glm/checkpoints/nishirokiy/outputs/runs/<run_id>/` on exit. For
warm-restart runs:

```
+pretrained_init=/mnt/glm/checkpoints/nishirokiy/outputs/runs/<run_id>/checkpoints/best.pt
```
