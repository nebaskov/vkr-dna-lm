# Agent Instructions

Research codebase for DNA language modeling. Plug-and-play: every component
is swappable via a Hydra `_target_` config and rooted on an ABC in its
package's `base.py`. Primary objective is **masked language modeling**.

---

## Doctrine (MUST)

1. **Plug-and-play architecture.** Every component (dataset, tokenizer,
   backbone, model, tracker, trainer, evaluator) inherits the ABC in its
   package's `base.py` and is instantiable via Hydra `_target_`. main.py
   imports no concrete class.
2. **`main.py` is a thin entry, ≤ 110 LOC, no new classes.** It loads the
   Hydra config, calls `hydra.utils.instantiate(...)` for each component,
   and dispatches on `cfg.mode in {train, eval}`. No isinstance branching,
   no manual config plumbing.
3. **Tokenizer + model = one entity at the config level.** No
   `configs/tokenizer/` group. The model's yaml owns both its tokenizer and
   backbone via nested `_target_`. Inside the model package the split lives
   as `tokenizer.py` (tokenization), `backbone.py` (representation),
   `model.py` (composition + LM head).
4. **MLM is the default training objective.** Every tokenizer exposes
   `mask_token_id`. Models accept `forward(input_ids, labels)` with
   `labels` using `-100` to mark non-masked positions (HF convention). The
   default `MLMCollator` applies the standard 15% masking policy
   (80% `[MASK]`, 10% random, 10% unchanged). Causal LM may exist behind a
   flag.
5. **GPU-only by default.** Tensors are created on `cfg.device` (cuda when
   available) and stay there. No `.cpu()` / `.numpy()` / `.item()` /
   `device='cpu'` outside the allow-list below. Forced CPU fallbacks must
   carry a `# CPU fallback: <reason>` comment.

   CPU-allowed cases (only these):
   - Disk I/O for data (FASTA parsing, BPE merges JSON, checkpoint files).
   - BPE training over text (`bpe.Tokenizer.fit`).
   - Scalar logging via `.item()` at logging-interval boundaries (not in
     hot per-step loops).
   - Final metric computation in evaluators that wrap sklearn / numpy.
   - Hydra config parsing and Python-side bookkeeping.
6. **Single output root for run *outputs*.** Every per-run artifact lives
   under `outputs/`:
   ```
   outputs/runs/<run_id>/{logs,checkpoints,artifacts,hydra}
   outputs/mlflow/{db.sqlite,artifacts}
   outputs/data/                # in-repo data caches (e.g. CHM13)
   ```
   No scattered output dirs (`out/`, `mlruns/`, top-level `mlflow.db`).
   Hydra `run.dir` writes to `outputs/runs/...`. Eval metrics / predictions
   / logs from `make eval` ALWAYS land in `outputs/runs/<run_id>/`, never
   under any shared/system path — outputs are per-clone, per-user.

   **Cross-user inputs go under `${shared:...}`, not `outputs/`.** Benchmark
   source data (DART-Eval Synapse mirror, BEND ERDA mirror, NT HF cache,
   genomic_benchmarks) is identical for every user on the host, often
   hundreds of GB, and would waste disk if duplicated per clone. It lives
   at `${SHARED_DIR:-/opt}/benchmarks/<name>/` and is referenced from
   configs as `data_dir: ${shared:benchmarks/<name>}` (see §8 for the
   resolver). On the team's Nebius VM the dir is `/opt/benchmarks`,
   `root:users` ownership, `2775` (setgid + group-writable) so any user
   in the `users` group can extend the cache.
7. **Default tracker: MLflow with sqlite backend.**
   `tracking_uri=sqlite:///${root:outputs/mlflow/db.sqlite}`,
   `artifact_root=${root:outputs/mlflow/artifacts}`. WandB and noop are
   alternates via `tracker=wandb` / `tracker=noop`. Inspect runs with
   `make mlflow` — runs `mlflow server` against the sqlite backend and
   binds to `0.0.0.0:5000` so remote hosts can connect. Override with
   `make mlflow MLFLOW_HOST=...` / `MLFLOW_PORT=...`.
   **WandB requires an auth credential.** Before any run with
   `tracker=wandb`, run `make wandb-check` — it succeeds if any of
   (a) `WANDB_API_KEY` env var is set, (b) `~/.netrc` has
   `machine api.wandb.ai`, or (c) the wandb CLI is already
   authenticated. On failure it prints setup instructions and exits
   with code 1. Set up via `uv run wandb login` (interactive, writes
   `~/.netrc`) or `export WANDB_API_KEY=<key>` (non-interactive); the
   key lives at <https://wandb.ai/authorize>.
8. **All paths in configs go through a resolver.** main.py runs
   `os.chdir(Path(__file__).resolve().parent)` first and calls
   `utils.paths.register_resolvers(ROOT)`, which exposes two OmegaConf
   resolvers:
   - `${root:<sub>}` → `<repo>/<sub>`. Use for per-user, in-repo paths
     (run outputs, MLflow store, in-repo data caches like `data/chm13`).
   - `${shared:<sub>}` → `${SHARED_DIR:-/opt}/<sub>`. Use for cross-user,
     host-wide assets on a shared VM (see §6 — benchmark source data
     lives here). Override the root via `SHARED_DIR` in `.env.shared`
     (default `/opt`).

   Configs use one of these resolvers or plain relative strings. **Raw
   absolute paths in configs are forbidden** — wrap them in a resolver
   so the path is portable across users and machines.
9. **Short, obvious names — no `DNA*` / `DNALM*` / `DNALLM*` prefixes.**
   Package paths disambiguate. ABCs use bare names (`Dataset`, `Tokenizer`,
   `Backbone`, `Model`, `Tracker`, `Trainer`, `Evaluator`); concrete
   classes use the same bare names scoped by package
   (`models.recursive.Model`, `trackers.mlflow.Tracker`).
   Imports inside `dna_llm/` are **flat** (cwd-rooted), e.g.
   `from models.base import Model`, `from trackers.mlflow import Tracker`.
   No `dna_llm.X.Y` prefix; main.py runs from inside `dna_llm/` so the
   package modules are at the cwd root.
10. **One responsibility per file.** `helpers.py` (utilities),
    `tokenizer.py` (tokenization), `backbone.py` (representation),
    `model.py` (integration), `download.py` (data fetching),
    `dataset.py` (indexing), `dataloader.py` (batching),
    `evaluator.py` (eval loop), `tracker.py` (experiment logging).
11. **Param/structure logging on every torch component.** Every `nn.Module`
    subclass uses `ParamLogMixin` from `models/base.py` to expose
    `num_params(trainable_only=True) -> int`, `summary() -> str`, and
    `log_summary() -> None`. The trainer calls `model.log_summary()` once
    at the start of `train()`.
12. **Pythonic + minimalist.** Stdlib + idiomatic torch. Smallest correct
    implementation wins. No defensive copies, no speculative kwargs,
    no helper-class-of-helpers. ABCs ≤ 5 methods. Dataclasses over
    hand-rolled `__init__`. Comprehensions over loops where natural.
    `pathlib` over `os.path`. Type hints everywhere.
    **No useless comments.** No comments that restate code. Comments only
    for non-obvious *why* (a hidden constraint, a workaround, a
    surprising invariant).
    **Docstrings: Google style, minimalist.** Docstrings are *optional*
    on private functions, helpers, and tests — type hints + good names
    carry the contract. When a docstring IS written, it MUST follow
    Google style (PEP 257 + the conventions from
    <https://google.github.io/styleguide/pyguide.html#383-functions-and-methods>):
    - First line: imperative one-line summary, ending in a period,
      ≤ 100 chars.
    - Optional blank line, then optional sections in this exact order:
      `Args:`, `Returns:`, `Yields:`, `Raises:`, `Examples:`, `Note:`.
    - Argument lines: `    name: description.` (4-space indent under the
      `Args:` header). Don't repeat the type — types live in the
      annotation.
    - Required on every **public** ABC class declared in any
      `*/base.py` file (`Dataset`, `Tokenizer`, `Backbone`, `Model`,
      `Tracker`, `Trainer`, `Evaluator`, `Task`). Public concrete
      classes inherit purpose from the ABC and only need a docstring
      when they introduce non-obvious behavior.
    - Forbidden: prose paragraphs that restate types, "Args" sections
      that just echo the signature, Sphinx `:param:` syntax,
      NumPy-style headers (`Parameters` / `----------`).
13. **Every new component has pytest coverage.** One test file per
    concrete module, importing it and exercising at least one method
    on a tiny synthetic input. No new module merges without its test.
14. **mypy strict + ruff check + ruff format MUST pass before commit.**
    Run via `make check`.
15. **Always run python through `uv`.** Never invoke bare `python`.
    Use `uv run python ...`, `uv run pytest ...`, `uv run mypy ...`,
    `uv run ruff ...`. Makefile targets and CI scripts must use the
    `uv run` prefix. Bare `python` is not on PATH on this system.
17. **Network downloads stream via `httpx`.** Never `urllib.request`,
    `requests.get(...).content`, or `subprocess curl`. Use
    `httpx.stream("GET", url)` and write chunks to a `*.partial` file
    that is `os.replace`d into place on success. This guarantees
    atomicity (no half-written files survive a kill -9), bounded
    memory (no `read()` of the whole body), and uniform timeout /
    proxy handling.
18. **Datasets stream from disk; never load the full corpus into RAM.**
    `Dataset.__getitem__` MUST read its bytes lazily — `mmap`, file
    seek, or per-record open. Loading every chromosome / record into a
    Python list at `load()` is forbidden because it multiplies by
    `num_workers` after fork and won't fit on commodity hardware.
    Build a one-time index of `(file, byte_offset, length)` tuples at
    `load()`; keep the raw bytes on disk.
19. **Retry transient I/O via `tenacity`.** Network downloads, MLflow
    sqlite writes, S3 puts, HF dataset fetches must use
    `@tenacity.retry(stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((httpx.HTTPError, OSError, ...)),
    before_sleep=before_sleep_log(logger, "WARNING"))`. Do not roll
    your own retry loops. Permanent errors (4xx, malformed input)
    must propagate immediately — wrap them in
    `tenacity.retry_if_not_exception_type(...)` if needed.
20. **`make check` must include coverage.** `pytest` runs with
    `--cov --cov-fail-under=80` (configured in `pyproject.toml`).
    Every new module added by the Writer agent must have a test that
    exercises at least one method on a tiny synthetic input. The
    Reference-checker agent + the Evaluator agent both verify the
    coverage gate passes before declaring a phase complete.
21. **Long-running jobs run in detached tmux sessions.** Any Makefile
    target whose runtime exceeds ~1 minute (training, eval,
    benchmark/data downloads, mlflow server) MUST launch under
    `tmux new-session -d -s dna_llm-<target>` so SSH disconnects
    don't kill the job. The Makefile pairs every long target `<x>`
    with a foreground sibling `<x>-fg` for inline runs (CI, debug,
    no-tmux contexts). The wrapper:
    - refuses to launch when a session with that name already exists
      (forces explicit `tmux-kill` / `tmux-attach`),
    - lets the session **exit cleanly** when the command finishes
      (no `remain-on-exit` — keeps `tmux ls` clean),
    - falls back to foreground if `tmux` is not on PATH.
    Persistent output lives at
    `outputs/runs/<run_id>/logs/<mode>.log` (set up by
    `utils/logging.setup_logging`); the tmux pane is for live
    observation only — do not treat it as durable storage.
    Helpers: `make tmux-list`, `make tmux-attach SESSION=<x>`,
    `make tmux-kill SESSION=<x>`. Naming convention:
    `<SESSION_PREFIX>-<target>` (default prefix `dna_llm`) keeps
    sessions namespaced when several projects share a host.
22. **Run identity propagates through every layer.** A single
    `cfg.run_id`
    (`${now:%Y-%m-%d}_${now:%H-%M-%S}_${hydra:runtime.choices.model}`)
    is the canonical name for the run and reused in: hydra
    `run.dir` (`outputs/runs/<run_id>/`), the loguru file sink
    (`outputs/runs/<run_id>/logs/<mode>.log`), the tmux session name
    (`dna_llm-train-<MODEL>` / `dna_llm-eval-<MODEL>`), and the
    tracker `start_run(name=run_id)` so MLflow / WandB show it.
    Concurrent runs of different models never collide.
23. **Full Hydra config is preserved with the run.** `main.py` logs
    the resolved config (`OmegaConf.to_yaml(cfg, resolve=True)`) to
    the log file at startup. Trainers MUST also (a) write
    `<out_dir>/config.yaml` once at the start of `train()`, and
    (b) embed the same dict under key `full_config` inside every
    `torch.save` checkpoint. `make train MODEL=<name>` /
    `make eval MODEL=<name>` route the model name through Hydra
    (`model=<name>`); arbitrary additional overrides go through
    `EXTRA="trainer.max_iters=100 dataloader.batch_size=8"`.
24. **Eval picks a checkpoint compatible with the requested config.**
    `make eval` selects via `utils.checkpoints.resolve_checkpoint`:
    `CKPT=<path>` > `RUN=<run_id>` > auto-discover the latest
    `outputs/runs/*_<MODEL>/checkpoints/{best,final}.pt`.
    `main.py` (via `utils.checkpoints.load_pretrained`) then loads the
    checkpoint, restores any `<run_dir>/tokenizer.json` (BPE vocabularies
    are non-parametric and need explicit persistence), and calls
    `assert_compatible(...)` to refuse loading when the eval-time
    `model._target_` or any architecture knob (`n_layer`, `n_head`,
    `n_embd`, `block_size`, `vocab_size`, `d_tok`, `d_backbone`) differs
    from the checkpoint's embedded `full_config`. Override the strict
    check with `eval_skip_compat_check=true` for cross-config experiments.

    Fine-tuned checkpoints carry an extra `finetune: {task, num_classes}`
    block inside `full_config` (set by `trainers.finetune.Trainer` when
    `mode=finetune` runs Schiff 2024 -- Caduceus per-task FT —
    `schiff2024caduceus`). `assert_compatible` still gates the backbone
    arch but logs an INFO line acknowledging the FT context; the
    classifier-head shape is task-specific and is rebuilt at FT-eval
    time, not compared. The same `load_pretrained` codepath serves
    `mode=eval` and `mode=finetune` — only the dispatch after differs.
26. **`max_iters` is in optimizer steps, not epochs.** One iter =
    `dataloader.batch_size × trainer.grad_accum_steps` micro-batches
    consumed and one optimizer/scheduler step. Tokens per iter =
    `batch_size × grad_accum_steps × dataloader.seq_length`. The
    cosine LR schedule is also keyed off `max_iters`, so changing it
    reshapes the LR curve, not just the stop time.

    Sizing recipe:
    - `iters_per_epoch ≈ ceil(len(dataset) / (batch_size × grad_accum_steps))`.
      For CHM13 v2.0 with the default config (`seq_length=2048`,
      `stride=2048`, `batch_size=64`, `grad_accum=1`) that's
      ~22 000 iters per epoch.
    - Pick a target token budget *or* number of epochs and convert.
      `max_iters = epochs × iters_per_epoch`, or
      `max_iters = target_tokens / (batch_size × grad_accum × seq_length)`.
    - `warmup_iters` should be 1–5% of `max_iters`.
    - Override at the CLI: `make train EXTRA="trainer.max_iters=100000 trainer.warmup_iters=2000"`.
    - **Resume changes the schedule** when `max_iters` changes between
      runs — that's intentional, not a bug. Plan the LR curve up front.

25. **Early stopping is wired in both trainers.** Vanilla:
    `trainer.early_stop_patience=N` + `trainer.early_stop_min_delta=δ`
    counts evals with no improvement and exits the loop when the
    counter hits `N`; the post-loop `final.pt` is suppressed via
    `_stopped_early`. Lightning: same two knobs propagate to a
    `lightning.pytorch.callbacks.EarlyStopping(monitor="val/loss")`
    callback, with `ModelCheckpoint(monitor="val/loss", save_top_k=K)`
    handling rolling best-k retention. Both require a `val_loader`;
    setting `early_stop_patience=0` (default) disables.
28. **Downloads MUST be idempotent and force-able.** Every
    `python -m <pkg>.download` script (CHM13, genomic_benchmarks,
    dart_eval, nt_benchmarks, bend) MUST: (a) skip work if a sentinel
    proves prior completion (existing FASTA, populated dataset dir,
    `.synapse.synced`, `.downloaded.revised`, …); (b) accept
    `--force` via `argparse` to redownload anyway. The Makefile
    forwards `make benchmarks FORCE=1` / `make data FORCE=1` as
    `--force` via `FORCE_FLAG := $(if $(FORCE),--force,)`.
    `make benchmarks-fg` launches all four download scripts **in
    parallel** (the loop backgrounds each `uv run python -m ...`, then
    `wait`s and reports a pass/fail summary); loguru's
    `evaluators.<src>.download` prefix keeps the interleaved output
    attributable. `BENCHMARKS="<subset>"` narrows which run. Benchmark
    downloads fetch **source data only** by default — the inputs needed
    to score *our* model — and skip the embeddings / predictions /
    checkpoints of the baseline models the benchmark papers evaluated,
    plus regenerable intermediates; a `--full` flag mirrors everything.
    Download scripts default `data_dir` to
    `utils.paths.shared("benchmarks", "<name>")` (i.e. `/opt/benchmarks/<name>`
    by default; overridable via `SHARED_DIR` env var or an explicit
    `--data-dir`/Python arg). Eval evaluators read the same path through the
    `${shared:benchmarks/<name>}` resolver in `configs/evaluator/*.yaml`.
    DART-Eval pulls `syn59522070` via `synapseclient`, authenticated by
    `SYNAPSE_AUTH_TOKEN` (loaded from `.env.shared` by
    `utils.env.load_env`); the default sync walks `syn.getChildren`
    keeping only `refs/`, each `task_*/input_data/`, and loose per-task
    files (`SHARED_DIRS` / `TASK_INPUT_DIRS`), while `--full` mirrors
    the whole project via `synapseutils.syncFromSynapse`. BEND clones
    its repo and likewise mirrors only the raw data from the ERDA share
    (`data/` task files + `data/genomes/`), skipping the share's
    `pretrained_models/` baseline checkpoints (`SKIP_TOP_DIRS`) and
    `.tar.gz` embedding bundles unless `--full`. NT benchmarks (revised)
    is a single-config HF dataset; one `load_dataset` call caches all
    tasks; the per-task `_load` filters by the `task` column.

27. **Two-file env split: shared vs personal.**
    `dna_llm/.env.shared` is **tracked in git** and holds team-wide
    values needed by every member (e.g. `SYNAPSE_AUTH_TOKEN` for
    DART-Eval data). `dna_llm/.env` is **gitignored** and holds each
    contributor's personal secrets (`WANDB_API_KEY`,
    `MISTRAL_API_KEY`, …). `utils.env.load_env()` (called from
    `main.py` first thing) loads `.env` first then `.env.shared` with
    `override=False`, so precedence is **shell > .env > .env.shared**.
    Do NOT add personal API keys, OAuth refresh tokens, or anything
    that uniquely identifies a single member to `.env.shared`. Tokens
    in `.env.shared` MUST have minimal scope (e.g. Synapse `view` +
    `download` only) and SHOULD be rotated whenever a member leaves.

    **`.env.shared` is NOT shipped inside the Docker image** —
    `.dockerignore` excludes it. Embedding the Synapse token would
    leak it to anyone with image-pull access (and to the world if
    the GHCR package is public). In container runtimes (Nebius
    Jobs), wire `SYNAPSE_AUTH_TOKEN` and any other secret env var
    via `--env-secret KEY=<mysterybox-secret>`; `load_env()` falls
    through silently when the file is absent.

16. **Cite sources for every borrowed concept.** Original work
    invented in this repo (the user's research — adaptive recursive
    tokenization, dDP non-overlapping pair selection, span-routing
    decoder, anything in `models/recursive/`) does NOT need a
    citation; it IS the contribution. When code, comments, docstrings,
    configs, or `README.md` use an algorithm, technique, dataset, or
    evaluation protocol borrowed from a *published* paper, you MUST:
    1. Add a BibTeX entry to `references.bib` at the project root if it
       is not already there. Use ASCII-safe keys formatted
       `<lastname><year><slug>` (lowercase), e.g. `devlin2019bert`,
       `sennrich2016bpe`, `su2024roformer`. Include `doi`, `url`, or
       `eprint` so the source is reachable.
    2. Add an inline citation comment **at the use site** of the
       form `# <Author> <Year> -- <short title> (<bibkey>)`, e.g.
       `# Devlin 2019 -- BERT (devlin2019bert)`. Place it on the line
       immediately above the borrowing or at the end of the relevant
       block. One citation per concept; not per call.
    3. README sections that describe a benchmark, dataset, or method
       MUST reference the same bibkey in parentheses, e.g.
       `(devlin2019bert)`.
    4. Cite the original paper, not a wrapper or repo. If only a code
       repo exists, cite that as `@misc` with `howpublished = {GitHub}`
       and a `url`.
    5. The **Reference-checker** subagent (see Execution methodology)
       owns this audit. Greppable rules:
       - any `references.bib` bibkey that does not appear in the source
         tree at least once outside the bib file is **orphan** (delete
         or use it);
       - any `# <Author> <Year>` style citation comment that does not
         match an existing bibkey is **dangling** (add the bib entry);
       - any new paper-derived concept added without an inline citation
         is a hard fail.
    6. The bib file is the single source of truth. Do not duplicate
       full citations into other files; reference by bibkey.

29. **Stateless cloud runs.** Every run is reproducible from a clean
    checkout + `s3://glm`. Local `outputs/` is per-machine scratch, not
    the source of truth — assume nothing about its contents on any host.
    No "warm VM" workflows; if a result is not on S3, it does not exist.

    **S3 layout (single source of truth).**

    ```
    s3://glm/
    ├── benchmarks/                       # frozen benchmark source data
    └── checkpoints/<user>/outputs/
        ├── data/{chm13,annotations}/     # corpora + derived TSVs
        ├── runs/<run_id>/                # train/eval/ft per-run dirs
        └── mlflow/                       # db.sqlite + artifacts
    ```

    Endpoint `https://storage.eu-north1.nebius.cloud`, region `eu-north1`.
    Personal HMAC creds: `nebius iam v2 access-key list` (or via
    MysteryBox for jobs). Read-only by convention.

    **Access modes.**

    - **Inside Nebius AI Jobs**: mount the bucket via
      `--volume s3://glm:/mnt/glm:ro:<aws-profile-or-secret>`.
      Reference in Hydra:
      `data.data_dir=/mnt/glm/checkpoints/<user>/outputs/data/chm13`.
      Outputs land in `/app/outputs/runs/<run_id>/` inside the container;
      a post-run hook (or job wrapper) syncs them back to
      `s3://glm/checkpoints/<user>/outputs/runs/<run_id>/` on exit.
    - **Outside Jobs**: use `mc`/`boto3` (CLI: `aws s3 ...` is fine if
      it works on your host) against the same endpoint. The Nebius CLI
      itself does not move objects — `nebius storage bucket` only
      manages buckets, not object I/O.

    **Job submission.** Use `nebius ai job create` (not
    `nebius compute job submit` — that subcommand does **not** exist).
    Required flags: `--name`, `--image`, `--platform` (`cpu-d3` or
    `gpu-h100-sxm`), `--preset` (e.g. `4vcpu-16gb`), `--volume`,
    `--env`, `--env-secret`, `--args`. CPU-only experiments (data prep,
    span/interpretability analysis, evaluators that don't need a
    forward pass at scale) MUST use `--platform cpu-d3 --preset
    4vcpu-16gb` and never request GPU. See
    [`docs/STATELESS_NEBIUS.md`](docs/STATELESS_NEBIUS.md) for the
    rendered command per experiment.

    **Image policy.** `master` is auto-built by
    `.github/workflows/build.yml` on every push (tags `:latest` and
    `:sha-<short>`). Other branches are built **on demand** via
    `workflow_dispatch` — run `make image` from the branch (= `gh
    workflow run build.yml --ref <branch>`) to publish
    `:sha-<short>`. No branch list in the YAML; the source of truth
    for "which SHA has an image" is the GHCR tag list. Job
    submissions MUST pin `--image ghcr.io/.../dna_llm:sha-<short>`
    to the SHA whose code they reproduce, not `:latest`. Cross-branch
    image reuse is OK only when the diff is irrelevant to the run
    path.

    **No DVC.** Versioning is run-id-keyed paths under `outputs/runs/`
    in S3, with the MLflow `db.sqlite` as the index. Don't introduce
    a second versioning layer.

---

## Layout

```
dna_llm/
  AGENTS.md
  CLAUDE.md
  README.md
  Makefile
  main.py
  pyproject.toml
  configs/
    config.yaml
    mode/{train,eval}.yaml
    data/<name>.yaml
    dataloader/<name>.yaml
    model/<name>.yaml         # owns tokenizer + backbone via nested _target_
    trainer/<name>.yaml
    tracker/<name>.yaml
    evaluator/<name>.yaml
  data/{base.py, <name>/{__init__, download, dataset, dataloader}.py}   # Python package; "data" not "datasets" to avoid HF lib collision
  models/{base.py, common.py, <name>/{__init__, helpers, tokenizer, backbone, model}.py}
  trackers/{base.py, noop.py, <name>/{__init__, tracker}.py}
  trainers/{base.py, <name>/{__init__, trainer, collator, schedule}.py}
  evaluators/{base.py, <name>/{__init__, download, evaluator}.py, <name>/tasks/{__init__, base, <task>.py}}
  outputs/                    # gitignored single output root
  tests/test_<package>_<name>.py
```

---

## How to add a new X

### Dataset
1. Subclass `data.base.Dataset` in `data/<name>/dataset.py`.
   Implement `load`, `__len__`, `__getitem__`, `stream_samples`.
2. Add `download.py` with a `download(data_dir)` function and a
   `__main__` guard.
3. Drop `configs/data/<name>.yaml` with `_target_: data.<name>.Dataset`.
4. Add `tests/test_data_<name>.py`.

> **Naming note**: the local Python package is `data/`, NOT `datasets/`,
> because the `datasets` name shadows the HuggingFace `datasets` library
> at import time and breaks every benchmark loader.

### Model
1. Create `models/<name>/{tokenizer,backbone,model}.py`. Inherit the
   ABCs from `models.base`. `Model.collator()` returns the right collator.
2. Drop `configs/model/<name>.yaml` with top-level `_target_` for the
   model and a nested `tokenizer:` block for the tokenizer.
3. Add `tests/test_models_<name>_*.py` for tokenizer, backbone, model.

### Tracker
1. Subclass `trackers.base.Tracker` in `trackers/<name>/tracker.py`.
2. Drop `configs/tracker/<name>.yaml` with `_target_`.
3. Add `tests/test_trackers_<name>.py` (mock the backend).

### Trainer
1. Subclass `trainers.base.Trainer` in `trainers/<name>/trainer.py`.
   Talk to the tracker via `self.tracker.*`, never import `wandb` /
   `mlflow` directly.
2. Drop `configs/trainer/<name>.yaml` with `_target_`.
3. Add `tests/test_trainers_<name>.py`.

### Evaluator
1. Subclass `evaluators.base.Evaluator` in
   `evaluators/<name>/evaluator.py`. Add a sibling `download.py`.
2. Each evaluator MUST own a `tasks/` subfolder containing
   **one file per task**. Each task subclasses `evaluators.base.Task`
   (typically via a benchmark-local `tasks/base.py` that fixes the
   load + score protocol for that benchmark). `tasks/__init__.py`
   re-exports the concrete task classes and assembles them into an
   `ALL = [...]` list. The evaluator's `tasks()` method instantiates
   the tasks (optionally filtered by `task_names`); the default
   `Evaluator.evaluate()` iterates them and prefixes each metric with
   the task name. README MUST list the source paper, repo URL, and
   task names for the benchmark.
3. Drop `configs/evaluator/<name>.yaml` with `_target_`.
4. Add `tests/test_evaluators_<name>.py` covering at least: evaluator
   inherits `Evaluator`, `tasks()` returns the expected list, and a
   `task_names` filter narrows the list.

---

## Execution methodology — agent team per task

For non-trivial tasks the orchestrator runs a four-agent loop:

- **Planner** (`Plan` subagent): drafts the diff plan and the pytest
  contract (test cases the writer must satisfy). No edits.
- **Writer** (general-purpose subagent): implements the plan + the test
  file + any new `references.bib` entries it needs. Runs `ruff format`
  and `pytest` on the new tests before finishing.
- **Evaluator** (`Explore` subagent, read-only): verifies the diff against
  the plan + this doctrine. Greps for naming violations, GPU-only
  violations, absolute paths, missing `_target_`, missing tests, missing
  `summary()` / `num_params()`. Returns a verdict; loops back to Writer
  if issues found.
- **Reference-checker** (`Explore` subagent, read-only, runs in parallel
  with the Evaluator): audits citation integrity for the diff. For every
  new/changed concept that comes from a paper (algorithm, dataset,
  technique, evaluation protocol, model architecture component), it
  must verify all four of these and report any failure:
  1. **Inline citation present at the use site** — a comment of the form
     `# <Author> <Year> -- <short title> (<bibkey>)` near the borrowed
     code (function, class, or block).
  2. **Bibkey resolves** — the bibkey appears as `@<type>{<bibkey>, ...}`
     in `references.bib`. No dangling citations.
  3. **No orphans** — every bibkey defined in `references.bib` is
     grep-cited at least once outside the bib file
     (`grep -rln <bibkey> --exclude=references.bib`). Unused entries
     must be removed.
  4. **README cross-reference** — when the diff touches a benchmark,
     dataset, or core method, the matching `README.md` section
     references the bibkey in parentheses, e.g. `(devlin2019bert)`,
     and the README §Citations table is up to date.

  The Reference-checker also flags concept introductions that have no
  citation at all (a paper-derived idea added without `references.bib`
  + inline comment is a hard failure). Loops back to Writer with a
  punch list of `(file:line, missing-bibkey, suggested-paper)` entries
  if anything fails.

Tasks are tracked via `TaskCreate` / `TaskUpdate`.

---

## Presentation

Slide decks (pre-defense, final defense) **do not** live in this
repo — they belong with the manuscript at
`../vkr-masters/predefense/` (see that repo's Makefile for the
`predefense` build target). Keep `dna_llm/` focused on the codebase.

---

## Commits

- Subject only — short and tight. No body. One of these prefixes:
  `add:`, `refactor:`, `fix:`, `update:`. Imperative mood,
  lower-case after the colon, ≤ 72 chars total.
- Examples: `refactor: split adaptive tokenizer`,
  `add: bend evaluator`, `fix: gitignore shadowing data package`,
  `update: mlflow target binds 0.0.0.0`.
- **Never add `Co-Authored-By: Claude` (or any AI co-author footer)
  to commit messages.** No `Generated with Claude Code` taglines.
- No `--no-verify` / `--no-gpg-sign` unless explicitly asked.

---

## Anti-patterns (DO NOT)

- Do not introduce concrete imports in `main.py`.
- Do not isinstance-branch on tokenizer / model type.
- Do not call `wandb.*` or `mlflow.*` outside the tracker package.
- Do not write absolute paths in configs.
- Do not write outside `outputs/` (other than source files).
- Do not transition tensors to CPU outside the allow-list without a
  `# CPU fallback: <reason>` comment.
- Do not name classes with `DNA*` / `DNALM*` / `DNALLM*` prefixes.
- Do not create unnecessary documentation files.
- Do not skip writing tests for new modules.
