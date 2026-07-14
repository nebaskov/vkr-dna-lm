# Claude Code Instructions

See [`AGENTS.md`](./AGENTS.md) for the full doctrine. Hard rules summary:

1. Plug-and-play: every component subclasses its package's `base.py` ABC
   and is instantiable via Hydra `_target_`. main.py imports no concrete
   class.
2. `main.py` ≤ 110 LOC, no new classes — hydra + instantiate + dispatch
   on `cfg.mode in {train, eval}`.
3. Tokenizer + model = one config entity. No `configs/tokenizer/` group.
4. **MLM** is the default training objective. Tokenizers expose
   `mask_token_id`; models accept `labels` with `-100` for non-masked
   positions.
5. **GPU-only.** No `.cpu()` / `.numpy()` / `.item()` outside the
   documented allow-list (see `AGENTS.md`). Forced CPU fallbacks need a
   `# CPU fallback: <reason>` comment.
6. **Single output root** under `outputs/`. **Default tracker** is MLflow
   with sqlite backend (`sqlite:///outputs/mlflow/db.sqlite`).
7. All paths relative to `main.py` (use the `${root:...}` resolver).
8. Short names. No `DNA*` / `DNALM*` / `DNALLM*` prefixes.
9. One responsibility per file (`tokenizer.py`, `backbone.py`,
   `model.py`, `download.py`, `dataset.py`, `tracker.py`, etc.).
10. Every torch component has `summary()` + `num_params()` +
    `log_summary()` via `ParamLogMixin`.
11. Pythonic + minimalist. Type hints everywhere. mypy strict + ruff must
    pass.
12. Every new component has pytest coverage.

Run `make check` (= ruff format + ruff check + mypy + pytest) before
declaring a phase complete.

**Always run python through uv: `uv run python ...`, `uv run pytest ...`,
`uv run mypy ...`, `uv run ruff ...`.** Bare `python` is not on PATH.

**Cite borrowed concepts.** Any algorithm, dataset, technique, or
evaluation protocol from a paper requires:
(1) a BibTeX entry in `references.bib` (key `<lastname><year><slug>`),
(2) an inline `# Author Year -- short title (bibkey)` comment at the
use site, (3) a `(bibkey)` reference in the relevant README section.
See AGENTS.md doctrine §16.

The **Reference-checker** agent (4th member of the agent team alongside
Planner / Writer / Evaluator) audits this on every non-trivial diff:
no orphans in `references.bib`, no dangling comments, no uncited
concepts. Run it in parallel with the Evaluator subagent.

**Personal override**
Check extra instructions in @.claude/project.md
