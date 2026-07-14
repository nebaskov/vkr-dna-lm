# dna_llm

Research codebase for DNA language modeling. Plug-and-play architecture
via Hydra: every component (dataset, model, tokenizer, backbone,
trainer, tracker, evaluator) is swappable through `_target_` configs.
Primary objective is **masked language modeling**.

## Quick start

```bash
make install          # uv sync runtime + dev deps
make doctor           # preflight: uv, python, torch, env, disk, tmux
make help             # cheat-sheet of every target
make train            # tmux-detached training run with the default config
make logs             # tail -f the latest run's log
```

## Install

```bash
make install
```

## Docker

The repo ships a small CUDA-enabled image (base
`nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04`, matching the CUDA 12.8 libs
bundled by torch 2.9.x in `uv.lock`). The build is multi-stage — a builder
stage materializes a frozen venv with `uv sync --frozen --no-dev`, and the
runtime stage carries only the venv plus the source tree. Default
`ENTRYPOINT` is `entrypoint.sh` and default `CMD` is `train`.

Build:

```bash
DOCKER_BUILDKIT=1 docker build -t dna_llm:latest .
# or pin the uv / cuda versions used during build:
DOCKER_BUILDKIT=1 docker build \
    --build-arg UV_VERSION=0.5.11 \
    --build-arg CUDA_TAG=12.8.1-cudnn-runtime-ubuntu22.04 \
    -t dna_llm:latest .
```

Run (GPU, persisted outputs):

```bash
docker run --rm --gpus all \
    -v "$(pwd)/outputs:/app/outputs" \
    dna_llm:latest                                  # default: train
```

Override the mode / Hydra knobs by passing extra args — they're forwarded
straight to `main.py`:

```bash
# different mode
docker run --rm --gpus all -v "$(pwd)/outputs:/app/outputs" \
    dna_llm:latest eval model=char evaluator=genomic_benchmarks

# arbitrary Hydra overrides
docker run --rm --gpus all -v "$(pwd)/outputs:/app/outputs" \
    dna_llm:latest train model=bpe trainer.max_iters=100 dataloader.batch_size=8

# fine-tune
docker run --rm --gpus all -v "$(pwd)/outputs:/app/outputs" \
    -e SYNAPSE_AUTH_TOKEN -e WANDB_API_KEY \
    dna_llm:latest finetune model=recursive evaluator=genomic_benchmarks

# Interactive shell for debugging.
docker run --rm -it --gpus all -v "$(pwd)/outputs:/app/outputs" \
    dna_llm:latest shell

# Anything other than {train,eval,finetune,shell,bash} is exec'd
# verbatim, so you can fully override the command:
docker run --rm --gpus all -v "$(pwd)/outputs:/app/outputs" \
    dna_llm:latest uv run pytest
```

GPU access requires the host to have an NVIDIA driver and the
[`nvidia-container-toolkit`](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
installed — the image does NOT bundle the runtime. Mount `outputs/` as
shown so checkpoints, MLflow's sqlite DB and run logs survive container
restarts. Set credentials (`WANDB_API_KEY`, `SYNAPSE_AUTH_TOKEN`, AWS
keys for DVC, etc.) with `-e VAR=value` or `--env-file .env`.

Convenience targets:

```bash
make docker-build                # build dna_llm:latest
make docker-run                  # run default CMD (train) with --gpus all
make docker-run ARGS="eval model=char"   # forward extra args / Hydra overrides
```

## Sweeps

Ablations run as one Nebius Job per cell (a "stateless" trial). Manifests in
[`configs/sweeps/`](configs/sweeps) declare axes × seeds; `tools/sweep.py`
enumerates the cells and submits them.

```bash
make sweep NAME=target_tokens  ARGS=--dry-run        # print the plan + commands
make sweep NAME=d_tok                                 # submit on Nebius
make sweep NAME=masking ARGS="--seeds 1,2,3"        # override seeds
```

Each cell propagates a `CELL_TAG` env var into `run_id`, the on-disk run
directory, the MLflow run name, and the `cell_tag` MLflow tag — so trials
are filterable in the UI without manual bookkeeping.

`d_tok` pairs `(d_tok, d_backbone)` via named model presets
(`configs/model/recursive_small.yaml`, `recursive.yaml`,
`recursive_large.yaml`) so the manifest stays a flat list of model names —
no shell-loop pairing.

## MLflow tracking

A small MLflow tracking server (see
[`docker/mlflow/`](docker/mlflow)) runs on a single Nebius Compute
instance against **Nebius Managed PostgreSQL** (backend store) and a
**Nebius S3 bucket** (artifact store). Credentials —
`MLFLOW_BACKEND_STORE_URI`, `MLFLOW_DEFAULT_ARTIFACT_ROOT`,
`MLFLOW_S3_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` —
are injected at container start by Nebius's secret service. The same
names are bound into every Nebius Job submitted by `tools/sweep.py`, and
the training container picks up `MLFLOW_TRACKING_URI` from env so all
trials log to the same server.

For one-off single-developer runs without the server, `MLFLOW_TRACKING_URI`
stays unset and the tracker falls back to
`sqlite:///outputs/mlflow/db.sqlite`. Inspect it with
`uv run mlflow server --backend-store-uri sqlite:///outputs/mlflow/db.sqlite`.

## Run

```bash
make data                          # download CHM13                        (tmux: dna_llm-data)
make train                         # MLM training (default MODEL=char)     (tmux: dna_llm-train-char)
make train MODEL=bpe               # train BPE model                       (tmux: dna_llm-train-bpe)
make train MODEL=recursive EXTRA="trainer.max_iters=50000 trainer.aux_loss_weight=0.5"
make train MODEL=char EXTRA="val_split=0.02 trainer.early_stop_patience=5"  # early stopping
make eval  MODEL=char              # auto-find latest *_char checkpoint    (tmux: dna_llm-eval-char)
make eval  MODEL=bpe RUN=2026-05-10_08-15-22_bpe       # specific run dir
make eval  MODEL=char CKPT=outputs/runs/.../iter_005000.pt  # explicit .pt
make eval-all MODEL=recursive CKPT=...  # run all 4 benchmarks in parallel    (tmux: dna_llm-eval-all-recursive)
make finetune MODEL=recursive BENCH=genomic_benchmarks CKPT=outputs/runs/.../best.pt
                                     # Caduceus-style per-task FT then test-set eval
                                     # (tmux: dna_llm-finetune-recursive-genomic_benchmarks)
make finetune MODEL=recursive BENCH=nt_benchmarks RUN=2026-05-16_..._recursive
make benchmarks                    # fetch all benchmark data, in parallel (tmux: dna_llm-benchmarks)
make benchmarks FORCE=1            # redownload all benchmarks even if cached
make benchmarks BENCHMARKS=bend    # fetch just one (or a subset)
make data       FORCE=1            # redownload CHM13 even if present
make mlflow                        # MLflow UI on 0.0.0.0:5000             (tmux: dna_llm-mlflow)
make wandb-check                   # verify WandB auth before tracker=wandb
make report                        # render Quarto eval report from outputs/runs/*/eval_results.json
make check                         # ruff format + lint + mypy + pytest
```

Each `make eval` writes `outputs/runs/<run_id>/eval_results.json`
(metrics + model / checkpoint / iter metadata) — **always**, even when
evaluation fails: then `metrics` is `{}` and `error` holds the exception
(e.g. an evaluator whose scoring isn't wired yet), so a run never vanishes
without a trace. `make report` aggregates every such file under
`outputs/runs/`, renders a grouped-bar PNG per benchmark into
`outputs/eval/plots/`, and produces the Quarto HTML at
`outputs/report/eval_report.html`. Requires the [Quarto CLI](https://quarto.org/docs/get-started/).

Pre-defense slides for the thesis live in the sibling repo
[`vkr-masters/predefense/`](../vkr-masters/predefense/) — build via
`cd ../vkr-masters && make predefense`.

`MODEL=<name>` routes through Hydra as `model=<name>`; valid names are
the file stems in `configs/model/` (`char`, `bpe`, `recursive`).
`EXTRA="..."` forwards arbitrary Hydra overrides
(e.g. `EXTRA="trainer.max_iters=100 dataloader.batch_size=8"`).
The chosen model also flows into the run id so concurrent runs of
different models never share session names, log files, or mlflow runs.

`make eval` resolves the checkpoint with this priority:
`CKPT=<path>` > `RUN=<run_id>` > auto-discover the latest
`outputs/runs/*_<MODEL>/checkpoints/{best,final}.pt`. The loaded
checkpoint's `full_config` is compared against the eval-time config;
mismatches in `model._target_` or arch knobs (`n_layer`, `n_embd`, …)
abort with a diff. Override with `EXTRA="eval_skip_compat_check=true"`
for cross-config experiments.

### Picking `max_iters`

`max_iters` is **optimizer steps**, not epochs. One iter consumes
`batch_size × grad_accum_steps` micro-batches and triggers one
optimizer + scheduler step. Tokens-per-iter =
`batch_size × grad_accum_steps × seq_length`. The LR cosine schedule
is also keyed off `max_iters`, so changing it reshapes the LR curve.

Sizing recipe:

```
iters_per_epoch  ≈ ceil(len(dataset) / (batch_size × grad_accum_steps))
max_iters        = epochs × iters_per_epoch
                   # or
                 = target_tokens / (batch_size × grad_accum_steps × seq_length)
warmup_iters     = 1–5 % of max_iters
```

For CHM13 with defaults (`seq_length=2048, stride=2048, batch_size=64, grad_accum=1`), 
one epoch ≈ 22 000 iters; the default `max_iters=10000`
covers ~0.45 epoch. Cheat sheet:

| Goal | `max_iters` | Notes |
|---|---|---|
| Smoke run (~1 min CPU) | 20 | + `model.n_layer=2 dataloader.batch_size=4` |
| 1 epoch on CHM13 | 22 000 | + `trainer.warmup_iters=500` |
| 5 epochs | 110 000 | + `trainer.warmup_iters=2000` |
| 1 B tokens seen | ~7 600 | with default batch/seq |

```bash
make train MODEL=char EXTRA="trainer.max_iters=100000 trainer.warmup_iters=2000"
```

Resuming with a *different* `max_iters` reshapes the LR curve to land
on the new endpoint — intentional, plan it up front.

**Early stopping** is available in both trainers:
`EXTRA="trainer.early_stop_patience=5 trainer.eval_interval=500"`
exits when val loss hasn't improved (by `early_stop_min_delta`) for
5 consecutive evals. Requires a val loader; default patience = 0
(disabled).

Long-running targets (`data`, `benchmarks`, `train`, `eval`, `mlflow`)
launch in a detached tmux session named `dna_llm-<target>[-MODEL]` so
SSH disconnects don't kill them. Each target has a `-fg` sibling that
runs in the current shell instead (`make train-fg`, `make eval-fg`,
…). Helpers:

```bash
make tmux-list                       # list all dna_llm-* sessions
make tmux-attach SESSION=train-char  # reattach to dna_llm-train-char
make tmux-kill   SESSION=train-char  # stop dna_llm-train-char
```

Override any component via Hydra:

```bash
uv run python main.py mode=train model=bpe trainer=lightning tracker=wandb
uv run python main.py mode=eval evaluator=dart_eval tracker=noop
uv run python main.py model.n_layer=12 trainer.max_iters=100000
```

## Layout

```
dna_llm/
  main.py                   # thin lego entry: hydra + instantiate + dispatch
  configs/                  # _target_-driven hydra configs
  data/{base,chm13/}        # Dataset ABC + concrete datasets ("data", not "datasets" — HF lib collision)
  models/{base,common,char/,bpe/,recursive/}
  trackers/{base,noop,mlflow/,wandb/}
  trainers/{base,vanilla/,lightning/}
  evaluators/{base, genomic_benchmarks/, dart_eval/, nt_benchmarks/, bend/}
  utils/logging.py
  outputs/                  # single output root (gitignored)
  tests/
```

Each evaluator has a `tasks/` subfolder; one file per task, each
subclassing the evaluator's `Task` base. The evaluator iterates `tasks()`
and aggregates the per-task metrics.

## Recursive merge scorer

The `recursive` model compresses base pairs by merging adjacent token pairs
over several levels. A learned `MergeScore` head ranks pairs; a hard dynamic
program picks a non-overlapping top-`k` per level. Because that selection is
discrete, the merge gate uses a **straight-through estimator**
(`bengio2013estimating`): the forward pass keeps the hard selection, while the
backward pass flows through the soft merge probability, so the language-model
loss trains the scorer directly. The auxiliary self-consistency loss
(`trainer.aux_loss_weight`) is now an optional regulariser and may stay at 0.

## Datasets

### CHM13 v2.0 (training corpus, `nurk2022t2t`)
- **Source**: T2T-CHM13 v2.0, no Y chromosome — Nurk et al. 2022,
  *Science*, "The complete sequence of a human genome"
  ([nurk2022t2t](references.bib)).
- **Download**: `https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/analysis_set/chm13v2.0_noY.fa.gz`
- **Local**: `outputs/data/chm13/chm13v2.0_noY.fa`
- **Module**: `data/chm13/`

## Benchmarks

### Genomic Benchmarks (`gresova2023genomic`)
- **Paper**: Grešová, Martinek, Čechák, Šimeček, Alexiou — "Genomic
  benchmarks: a collection of datasets for genomic sequence classification",
  *BMC Genomic Data* 24:25 (2023). DOI: [10.1186/s12863-023-01123-8](https://doi.org/10.1186/s12863-023-01123-8).
- **Repo**: <https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks>
- **Pypi**: `genomic-benchmarks` (used by `evaluators/genomic_benchmarks/download.py`)
- **Tasks** (`evaluators/genomic_benchmarks/tasks/`): `human_nontata_promoters`,
  `human_enhancers_cohn`, `human_enhancers_ensembl`, `human_ensembl_regulatory`,
  `human_ocr_ensembl` (+ demo/dummy variants from the package).
- **Format**: per-class `.txt` files under `<dataset>/<split>/<label>/`,
  binary classification.

### Nucleotide Transformer Downstream Tasks (`dallatorre2024nucleotide`)
- **Paper**: Dalla-Torre, Gonzalez, Mendoza-Revilla *et al.* — "Nucleotide
  Transformer: building and evaluating robust foundation models for human
  genomics", *Nature Methods* (2024). DOI:
  [10.1038/s41592-024-02523-z](https://doi.org/10.1038/s41592-024-02523-z).
  bioRxiv: [10.1101/2023.01.11.523679](https://doi.org/10.1101/2023.01.11.523679).
- **HF dataset (revised, recommended)**: <https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised>
- **HF dataset (original)**: <https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks>
- **Tasks** (`evaluators/nt_benchmarks/tasks/`): 18 binary / multiclass
  classification tasks — `promoter_all/tata/no_tata`,
  `enhancers`, `enhancers_types`, `splice_sites_all/acceptor/donor`,
  `H3`, `H4`, `H3K4me1/2/3`, `H3K9ac`, `H3K14ac`, `H4ac`, `H3K36me3`,
  `H3K79me3`. Sequence lengths 200–600 bp.
- **Data**: `evaluators/nt_benchmarks/download.py` only caches the HF
  dataset (sequences + labels) — no model checkpoints or embeddings ship
  with it, so there is nothing to prune.

### DART-Eval (`patel2024dart`)
- **Paper**: Patel, Singhal, Wang, Pampari, Kasowski, Kundaje —
  "DART-Eval: A Comprehensive DNA Language Model Evaluation Benchmark on
  Regulatory DNA", *NeurIPS 2024 Datasets & Benchmarks Track*.
  arXiv: [2412.05430](https://arxiv.org/abs/2412.05430). OpenReview:
  <https://openreview.net/forum?id=qR0x6H5WUX>.
- **Repo**: <https://github.com/kundajelab/DART-Eval>
- **Tasks** (`evaluators/dart_eval/tasks/`):
  **Task 1 — paired-control cCRE prioritization (implemented, zero-shot)**: for
  each ENCODE cCRE (`ENCFF420VPZ.bed`) it scores a `window`-bp genomic region vs.
  a matched control with the cCRE span dinucleotide-shuffled (`altschul1985dinuc`);
  reports `accuracy` (fraction where the real region has lower per-token NLL — the
  upstream headline) and `mean_logratio`.
  **Task 2 — TF-motif footprinting (implemented, zero-shot)**: each HOCOMOCO v12
  motif consensus (`H12CORE_meme_format.meme`) is inserted into random genomic
  background windows vs. a scrambled-consensus control; reports `footprint_accuracy`
  (per-motif fraction where the real-motif insert beats the scrambled one,
  macro-averaged — the upstream metric) and `mean_logratio`.
  **Task 3 — cell-type peak classification (implemented, probed)**: `data.h5`
  ships 500-bp one-hot peaks with a 5-way cell-type label; a `LogisticRegression`
  probe on mean-pooled embeddings is fit on `train` and scored on `test` —
  reports `accuracy` (DART-Eval's metric) + macro `f1`.
  **Task 4 — chromatin-activity regression (implemented, probed)**: per cell type
  `data.h5` ships 2114-bp one-hot peaks with a log ATAC read-count target; a
  `Ridge` probe is fit per cell type — reports the Pearson correlation per cell
  and `pearson_mean`.
  **Task 5 — counterfactual variant-effect prediction (implemented, zero-shot
  likelihood)**: for each QTL in `Afr.CaQTLS.tsv` / `yoruban.dsqtls.benchmarking.tsv`
  it scores the reference and alternate windows with the model's per-token NLL
  and reports AUROC / AUPRC of `|ΔNLL|` separating significant QTLs from controls
  (the upstream `get_precision_recall_auc(ctrl, sig)` metric).
  The evaluator exposes `max_samples` (caps elements/motifs/variants for the
  zero-shot tasks, probe-set sequences for 3/4) and `chromosomes` (restricts the
  coordinate tasks 1/2/5 to a chromosome subset — a fast-eval knob).
- **Data**: needs `SYNAPSE_AUTH_TOKEN` (Synapse project `syn59522070`).
  `evaluators/dart_eval/download.py` pulls **source data only** — `refs/`
  (genome references), each `task_*/input_data/`, and the loose per-task
  `data.h5` — and prunes everything else (`processed_inputs/`, `embeddings/`,
  `clustering/`, `outputs/`, …, i.e. the regenerable intermediates and the
  precomputed embeddings / predictions / probed & fine-tuned checkpoints of
  the baseline models the paper evaluated). Pass `--full` (or
  `download(..., full=True)`) to mirror the whole project.
- **Note**: DART-Eval evaluates models in three tiers — **zero-shot**,
  **probed** (a classifier/regressor head on frozen embeddings), and
  **fine-tuned** (the whole model trained per task). Tasks 1/2/5 here are the
  zero-shot tier: they score sequences with `Model.token_logprobs` — proper
  masked per-position pseudo-log-likelihood `log P(x_i | x_{≠i})` for an MLM
  (one masked forward per token), or the causal `log P(x_i | x_<i)` — the
  upstream protocol, not the trivial scalar training loss (which a bidirectional
  MLM drives to ~0 by copying its input). They score the whole window rather
  than the cCRE-span / variant-token sub-range and skip reverse-complement
  augmentation. Tasks 3/4 have **no zero-shot variant in the paper** and are
  implemented as the **probed** tier (a linear probe on mean-pooled embeddings,
  not BEND/DART's deeper downstream head — a documented approximation). The
  *fine-tuned* tier is not implemented. The masked pass is ~`T/batch_size`
  forwards per sequence — use `max_samples` / `chromosomes` to bound runtime.

### BEND (`marin2024bend`)
- **Paper**: Marin, Teufel, Horlacher, Madsen, Pultz, Winther, Boomsma —
  "BEND: Benchmarking DNA Language Models on Biologically Meaningful
  Tasks", *ICLR 2024*. arXiv:
  [2311.12570](https://arxiv.org/abs/2311.12570). OpenReview:
  <https://openreview.net/forum?id=uKB4cFNQFg>.
- **Repo**: <https://github.com/frederikkemarin/BEND>
- **Tasks** (`evaluators/bend/tasks/`):
  **`chromatin_accessibility` (125 labels), `histone_modification` (18),
  `cpg_methylation` (7) — implemented**: these are 512-bp inputs → one
  multi-label output bin, so each region's mean-pooled token embedding
  (`Model.embed_tokens`) feeds a `MultiOutputClassifier(LogisticRegression)`
  fit on the `train` split; `auroc_macro` is the mean per-label AUROC on `test`
  (BEND's `auroc` metric; the `.bed` `label` column is a comma-separated index
  list, multi-hot encoded — matching `bend.io.sequtils`). Constant-in-train
  label columns are dropped; `n_labels` and `max_samples` are constructor knobs.
  **`variant_effect` — implemented (zero-shot)**: header-driven parser pulls
  `chromosome / pos / ref / alt / label` from each of `variant_effects_disease.bed`
  and `variant_effects_expression.bed`; for each variant `|ΔNLL(ref, alt)|` via
  `masked_pseudo_nll` over a `window`-bp window → per-file AUROC vs `label`.
  **`gene_finding` (9-class per-nucleotide), `enhancer_annotation` (binary
  per-128bp-bin) — implemented (chunked probe)**: each labelled region is split
  into fixed `CHUNK`-bp windows (128 bp), every window is embedded + mean-pooled
  (`Model.embed_tokens`) and a `LogisticRegression` probe is fit over the chunk
  features — per-nucleotide labels (`gene_finding.hdf5`) are voted to a per-chunk
  majority, per-bin labels (`enhancer_annotation.hdf5`) are indexed directly.
  `gene_finding` reports `mcc` (Matthews correlation, BEND's metric) on the
  `test` split; `enhancer_annotation` reports `auprc` holding out CV `part10`.
  `splice_site` stays a scaffold and raises `NotImplementedError` — no
  splice-site data on the ERDA share.
- **Data**: `evaluators/bend/download.py` clones the repo and mirrors the
  ERDA data share — **raw data only**: `data/<task>/*.bed|*.csv|*.hdf5`
  plus the reference genomes under `data/genomes/`. The share's
  `pretrained_models/` (ConvNet / AWD-LSTM / ResNet-LM baseline
  checkpoints, see `SKIP_TOP_DIRS`) and any `.tar.gz` embedding bundles
  are skipped; pass `--full` (or `download(..., full=True)`) to mirror
  them too. Genome FASTAs are multi-GB.
- **Note**: the implemented probes are a linear probe on (mean-pooled or
  chunked) embeddings rather than BEND's per-position downstream CNN — exact for
  the 512-bp → 1-bin tasks; for `gene_finding` / `enhancer_annotation` the
  chunked probe embeds each 128-bp window independently (no cross-window
  context) and is a documented approximation of BEND's per-position protocol,
  so its `mcc` / `auprc` will not match the paper's CNN numbers exactly. The
  `evaluator.max_samples` knob caps regions per split (variants for
  `variant_effect`) — embedding the full 1-2 M-region probe tasks is multi-day,
  so set it for anything but a paper-scale run. Genome choice per task is a
  `GENOME_FILE` ClassVar (`GRCh37.no-chr.fa` for the assay-based beds whose
  chroms are `chr`-less, `GRCh38.primary_assembly.genome.fa` otherwise).

## Add a component

Subclass the package's `base.py` ABC, drop a yaml in
`configs/<group>/<name>.yaml` with `_target_:`, add a test in
`tests/test_<package>_<name>.py`. For evaluators, add one file per task
under `evaluators/<name>/tasks/` and register it in
`evaluators/<name>/tasks/__init__.py`. See [`AGENTS.md`](./AGENTS.md).

## Fine-tuning

`genomic_benchmarks` (gresova2023genomic) and `nt_benchmarks`
(dallatorre2024nucleotide) are **supervised classification** benchmarks —
the original papers and Caduceus (schiff2024caduceus) report numbers after
fine-tuning the pretrained LM per task, not zero-shot. To match that
protocol, `make finetune` runs Schiff-style full FT: every backbone
parameter unfrozen, a fresh `ClassifierHead` per task, train on each task's
train split (with a 10% val carve-out + early stopping), then write
test-set metrics straight into `eval_results.json`: `accuracy`, `mcc`
(Matthews correlation — the Nucleotide Transformer headline metric),
macro-`f1`, and `auroc` for binary tasks.

```bash
make finetune MODEL=recursive BENCH=genomic_benchmarks \
    CKPT=outputs/runs/<pretrain_run>/checkpoints/best.pt \
    EXTRA="trainer.max_epochs=5 trainer.batch_size=64"
```

Outputs land at `outputs/runs/ft_<run_id>/`:

```
checkpoints/best_<task>.pt   # FT'd backbone + head, `full_config.finetune={task, num_classes}`
tasks/<task>/                # per-task inner train log + val checkpoints
eval_results.json            # aggregated test-set metrics per task
```

BEND (marin2024bend) and DART-Eval (patel2024dart) already match their
paper protocols (frozen-embedding probe + zero-shot likelihood respectively);
keep running them via `make eval`.

## Doctrine

See [`AGENTS.md`](./AGENTS.md) — full rules for plug-and-play,
GPU-only, MLM, naming, paths, output root, tracker default,
tests, mypy strict, ruff. Run `make check` before declaring a
phase complete.

## Default tracker

MLflow with sqlite backend at `outputs/mlflow/db.sqlite`. Inspect runs:

```bash
make mlflow                         # serves on 0.0.0.0:5000 by default
make mlflow MLFLOW_PORT=8080        # override port
make mlflow MLFLOW_HOST=127.0.0.1   # bind to localhost only
```

```bash
`make mlflow` runs `mlflow server` against
`outputs/mlflow/db.sqlite` with artifact root
`outputs/mlflow/artifacts` and binds to `0.0.0.0` so remote machines
on the same network can connect.


To view metrics in the browser login via ssh to the server with port forwarding (substitute `MLFLOW_PORT` to the real number).

```bash
ssh -L MLFLOW_PORT:localhost:MLFLOW_PORT username@host
```

Then access `localhost:MLFLOW_PORT` in the web browser.


## Citations

All borrowed concepts are cataloged in [`references.bib`](references.bib).
Inline citation comments at the use site point back to the bibkey
(see AGENTS.md doctrine §16). Methods used:

| Concept | Where | Bibkey |
|---|---|---|
| Transformer / multi-head attention | `models/common.py` | `vaswani2017attention` |
| Bidirectional MLM (15% / 80-10-10) | `trainers/vanilla/collator.py` | `devlin2019bert` |
| Byte-pair encoding | `models/bpe/tokenizer.py` | `sennrich2016bpe` |
| Rotary position embeddings | `models/common.py` | `su2024roformer` |
| AdamW decoupled weight decay | `trainers/vanilla/trainer.py` | `loshchilov2019adamw` |
| SGDR cosine annealing | `trainers/vanilla/schedule.py` | `loshchilov2017sgdr` |
| Mixed-precision training (AMP) | `trainers/vanilla/trainer.py` | `micikevicius2018amp` |
| Hydra config framework | `main.py`, `configs/` | `yadan2019hydra` |
| CHM13 v2.0 reference genome | `data/chm13/` | `nurk2022t2t` |
| Genomic Benchmarks | `evaluators/genomic_benchmarks/` | `gresova2023genomic` |
| Nucleotide Transformer benchmarks | `evaluators/nt_benchmarks/` | `dallatorre2024nucleotide` |
| DART-Eval | `evaluators/dart_eval/` | `patel2024dart` |
| BEND | `evaluators/bend/` | `marin2024bend` |
