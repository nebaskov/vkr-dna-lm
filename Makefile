.PHONY: help install fmt lint type test check doctor \
        data benchmarks train eval eval-all finetune report \
        data-fg benchmarks-fg train-fg eval-fg eval-all-fg finetune-fg \
        runs logs wandb-check tmux-list tmux-attach tmux-kill clean \
        docker-build docker-run sweep

# `make help` is the default — print the cheat-sheet instead of silently
# rebuilding a phony target when someone types `make` alone.
.DEFAULT_GOAL := help

# Model override for train / eval. Pass through to Hydra.
# Use the config name in configs/model/<MODEL>.yaml: char | bpe | recursive.
MODEL ?= char

# Extra Hydra overrides forwarded to main.py (e.g. EXTRA="trainer.max_iters=100").
EXTRA ?=

TMUX           = tmux
SESSION_PREFIX = dna_llm

help:
	@awk 'BEGIN { \
		print "dna_llm — common targets (run `make <target>`)"; \
		print ""; \
	}; \
	/^# === / { sub(/^# === /, ""); sub(/ ===.*$$/, ""); printf "\n\033[1m%s\033[0m\n", $$0; next }; \
	/^[a-zA-Z0-9_.-]+:.*## / { \
		split($$0, a, ":.*## "); \
		printf "  \033[36m%-22s\033[0m %s\n", a[1], a[2]; \
	}' $(MAKEFILE_LIST)
	@echo ""
	@echo "Common env overrides: MODEL=<char|bpe|recursive>  EXTRA=\"k=v ...\""
	@echo "                     CKPT=<path>  RUN=<run_id>  FORCE=1  BENCH=<name>"

# === Dev loop ===

install: ## install runtime + dev deps via uv
	uv sync --extra dev

fmt: ## ruff format
	uv run ruff format .

lint: ## ruff check
	uv run ruff check .

type: ## mypy strict
	uv run mypy .

test: ## pytest with coverage
	uv run python -m pytest

check: fmt lint type test ## fmt + lint + type + test (run before commit)

# Preflight: cheap, read-only checks the user can run on a fresh clone /
# VM to confirm the box is ready. No installs, no side effects, no exit
# on individual failures — we want to see EVERY missing piece at once.
doctor: ## sanity-check uv, python, gpu, env, disk, tmux
	@ok=0; bad=0; \
	check() { \
		label="$$1"; shift; \
		if "$$@" >/dev/null 2>&1; then \
			printf "  \033[32mok\033[0m   %s\n" "$$label"; ok=$$((ok+1)); \
		else \
			printf "  \033[31mFAIL\033[0m %s\n" "$$label"; bad=$$((bad+1)); \
		fi; \
	}; \
	echo "dna_llm doctor"; echo; \
	echo "tooling:"; \
	check "uv on PATH"        command -v uv; \
	check "tmux on PATH"      command -v $(TMUX); \
	check "docker on PATH"    command -v docker; \
	check ".venv populated"   test -x .venv/bin/python; \
	echo; echo "python + torch:"; \
	uv run python -c "import sys; print(f'  python {sys.version.split()[0]}')" 2>/dev/null || echo "  (uv run python failed)"; \
	uv run python -c "import torch; print(f'  torch {torch.__version__}  cuda={torch.cuda.is_available()}  devices={torch.cuda.device_count()}')" 2>/dev/null || echo "  (torch import failed — run \`make install\`)"; \
	echo; echo "config + env:"; \
	check ".env.shared present"    test -f .env.shared; \
	check "SYNAPSE_AUTH_TOKEN set" sh -c 'set -a; . ./.env.shared 2>/dev/null || true; [ -n "$$SYNAPSE_AUTH_TOKEN" ]'; \
	check "outputs/ writable"      sh -c 'mkdir -p outputs && test -w outputs'; \
	echo; echo "disk (outputs/):"; \
	df -h outputs 2>/dev/null | tail -n +1 | sed 's/^/  /'; \
	echo; echo "tmux sessions:"; \
	$(TMUX) list-sessions -F "  #S (started #{session_created_string})" 2>/dev/null | grep "^  $(SESSION_PREFIX)-" \
		|| echo "  none"; \
	echo; \
	printf "summary: %d ok, %d fail\n" $$ok $$bad; \
	[ $$bad -eq 0 ]

# === Foreground entry points ===
# Run in the current shell; ctrl-C kills them. Use the unsuffixed targets
# (`make train`, `make eval`, …) for detached tmux launches.

# FORCE=1 → re-download even if cached.
FORCE_FLAG := $(if $(FORCE),--force,)

data-fg: ## download CHM13 corpus (foreground)
	uv run python -m data.chm13.download $(FORCE_FLAG)

# All benchmark downloads run in parallel; loguru prefixes every line with
# `evaluators.<src>.download` so the interleaved output stays attributable.
BENCHMARKS ?= genomic_benchmarks dart_eval nt_benchmarks bend
benchmarks-fg: ## fetch all benchmark data in parallel (foreground)
	@pids=""; \
	for src in $(BENCHMARKS); do \
		echo "==== launching $$src ===="; \
		uv run python -m evaluators.$$src.download $(FORCE_FLAG) & \
		pids="$$pids $$!=$$src"; \
	done; \
	failed=""; ok=""; \
	for ps in $$pids; do \
		pid=$${ps%%=*}; src=$${ps##*=}; \
		if wait $$pid; then ok="$$ok $$src"; else failed="$$failed $$src"; fi; \
	done; \
	echo; echo "==== summary ===="; \
	[ -n "$$ok" ]     && echo "ok:   $$ok"; \
	[ -n "$$failed" ] && echo "FAIL: $$failed"; \
	[ -z "$$failed" ]

train-fg: ## MLM training (foreground)
	uv run python main.py mode=train model=$(MODEL) $(EXTRA)

# Eval picks a checkpoint via (priority order):
#   CKPT=<path>      explicit .pt file
#   RUN=<run_id>     run dir under outputs/runs/<run_id>
#   (auto)           latest outputs/runs/*_$(MODEL)/checkpoints/{best,final}.pt
EVAL_CKPT_OVERRIDE := $(if $(CKPT),checkpoint=$(CKPT),$(if $(RUN),checkpoint=$(RUN),))
eval-fg: ## eval one benchmark against MODEL/CKPT/RUN (foreground)
	uv run python main.py mode=eval model=$(MODEL) $(EVAL_CKPT_OVERRIDE) $(EXTRA)

# Run every benchmark evaluator against one (MODEL, CKPT/RUN) — all in parallel.
# Each launch gets a distinct run_id (`eval_<batch-ts>_<MODEL>_<ev>`) so the
# outputs/runs/ dirs and JSON results don't collide; loguru's per-run sink keeps
# the interleaved stdout attributable. NOTE: the runs share the GPU — if it OOMs,
# narrow EVAL_ALL or run them in two passes.
# Caduceus-style supervised FT against one benchmark (genomic_benchmarks or nt_benchmarks).
# Per-task: unfreeze backbone, attach a ClassifierHead, fit on train/val, score on test.
# Schiff 2024 -- Caduceus full FT (schiff2024caduceus). BEND/DART-Eval already
# match their paper protocols and should be run via `make eval`, not finetuned.
BENCH ?= genomic_benchmarks
finetune-fg: ## Caduceus-style per-task FT then test eval (foreground)
	uv run python main.py mode=finetune model=$(MODEL) evaluator=$(BENCH) \
	    $(EVAL_CKPT_OVERRIDE) $(EXTRA)

EVAL_ALL ?= genomic_benchmarks nt_benchmarks dart_eval bend
eval-all-fg: ## eval all 4 benchmarks in parallel (foreground)
	@base=eval_$$(date +%Y-%m-%d_%H-%M-%S)_$(MODEL); \
	pids=""; \
	for ev in $(EVAL_ALL); do \
		echo "==== launching eval $$ev (run_id=$${base}_$$ev) ===="; \
		$(MAKE) eval-fg MODEL='$(MODEL)' CKPT='$(CKPT)' RUN='$(RUN)' \
		         EXTRA="evaluator=$$ev run_id=$${base}_$$ev $(EXTRA)" & \
		pids="$$pids $$!=$$ev"; \
	done; \
	failed=""; ok=""; \
	for ps in $$pids; do \
		pid=$${ps%%=*}; ev=$${ps##*=}; \
		if wait $$pid; then ok="$$ok $$ev"; else failed="$$failed $$ev"; fi; \
	done; \
	echo; echo "==== summary ===="; \
	[ -n "$$ok" ]     && echo "ok:   $$ok"; \
	[ -n "$$failed" ] && echo "FAIL: $$failed"; \
	[ -z "$$failed" ]

# Build the Quarto evaluation report from every outputs/runs/*/eval_results.json.
# Generates PNG plots + a markdown results fragment, then renders the HTML.
report: ## render the eval report HTML from outputs/runs/*
	@command -v quarto >/dev/null 2>&1 || { \
		echo "quarto CLI not found — install from https://quarto.org/docs/get-started/"; \
		exit 1; \
	}
	uv run python -m utils.plots
	uv run quarto render report/eval_report.qmd
	@echo "report → outputs/report/eval_report.html"

# === Long-running tmux launches ===
# Detached, named tmux sessions so SSH disconnects don't kill the job.
# Reattach with `make tmux-attach SESSION=<name>`.
# Conventions: session = "$(SESSION_PREFIX)-<target>"; refuses to launch when
# a session with that name already exists.

# usage: $(call tmux_run,<short_name>,<shell_command>)
define tmux_run
	@if ! command -v $(TMUX) >/dev/null 2>&1; then \
		echo "tmux not installed; falling back to foreground."; \
		$(2); \
		exit 0; \
	fi
	@if $(TMUX) has-session -t $(SESSION_PREFIX)-$(1) 2>/dev/null; then \
		echo "tmux session '$(SESSION_PREFIX)-$(1)' already running."; \
		echo "  attach: make tmux-attach SESSION=$(1)"; \
		echo "  kill:   make tmux-kill   SESSION=$(1)"; \
		exit 1; \
	fi
	$(TMUX) new-session -d -s $(SESSION_PREFIX)-$(1) -c $(CURDIR) "$(2)"
	@echo "launched in tmux session '$(SESSION_PREFIX)-$(1)' (auto-exits when done)."
	@echo "  attach (live output): make tmux-attach SESSION=$(1)"
	@echo "  list / kill:          make tmux-list  /  make tmux-kill SESSION=$(1)"
endef

# tmux server inherits its env from when it first started, NOT from the
# current shell, so MAKEFLAGS does NOT propagate to sessions launched here.
# Forward command-line variables (MODEL, EXTRA, FORCE, CKPT, RUN) explicitly
# on the inner $(MAKE) line. Single quotes around $(EXTRA) etc. survive the
# outer "..." that wraps the tmux command (literal inside double quotes) and
# keep multi-token values as a single make-variable assignment.
data: ## download CHM13 in a detached tmux session
	$(call tmux_run,data,$(MAKE) data-fg FORCE='$(FORCE)')

benchmarks: ## download all benchmarks in a detached tmux session
	$(call tmux_run,benchmarks,$(MAKE) benchmarks-fg FORCE='$(FORCE)')

train: ## train MODEL in a detached tmux session
	$(call tmux_run,train-$(MODEL),$(MAKE) train-fg MODEL='$(MODEL)' EXTRA='$(EXTRA)')

eval: ## eval MODEL/CKPT/RUN in a detached tmux session
	$(call tmux_run,eval-$(MODEL),$(MAKE) eval-fg MODEL='$(MODEL)' EXTRA='$(EXTRA)' CKPT='$(CKPT)' RUN='$(RUN)')

eval-all: ## eval all 4 benchmarks in parallel under one tmux session
	$(call tmux_run,eval-all-$(MODEL),$(MAKE) eval-all-fg MODEL='$(MODEL)' EXTRA='$(EXTRA)' CKPT='$(CKPT)' RUN='$(RUN)')

finetune: ## FT MODEL on BENCH in a detached tmux session
	$(call tmux_run,finetune-$(MODEL)-$(BENCH),$(MAKE) finetune-fg MODEL='$(MODEL)' BENCH='$(BENCH)' EXTRA='$(EXTRA)' CKPT='$(CKPT)' RUN='$(RUN)')

tmux-list: ## list active dna_llm tmux sessions
	@$(TMUX) list-sessions -F "#S #{session_attached} #{session_created_string}" 2>/dev/null \
		| grep "^$(SESSION_PREFIX)-" || echo "no $(SESSION_PREFIX) sessions running"

tmux-attach: ## attach to SESSION=<name>
	@if [ -z "$(SESSION)" ]; then \
		echo "usage: make tmux-attach SESSION=<name>"; \
		echo "available: train, eval, finetune, data, benchmarks"; \
		exit 1; \
	fi
	$(TMUX) attach -t $(SESSION_PREFIX)-$(SESSION)

tmux-kill: ## kill SESSION=<name>
	@if [ -z "$(SESSION)" ]; then \
		echo "usage: make tmux-kill SESSION=<name>"; \
		exit 1; \
	fi
	@if $(TMUX) has-session -t $(SESSION_PREFIX)-$(SESSION) 2>/dev/null; then \
		$(TMUX) kill-session -t $(SESSION_PREFIX)-$(SESSION); \
		echo "killed $(SESSION_PREFIX)-$(SESSION)"; \
	else \
		echo "no session '$(SESSION_PREFIX)-$(SESSION)'"; \
	fi

# === Observability ===

# `make runs` — list the 20 most recent outputs/runs/, latest first, with one
# line per run showing mtime, presence of best/final.pt, and the run dir.
runs: ## list recent outputs/runs (latest first)
	@if [ ! -d outputs/runs ]; then echo "(no outputs/runs/ yet)"; exit 0; fi
	@ls -1tdr outputs/runs/*/ 2>/dev/null | tail -n 20 | while read -r dir; do \
		ts=$$(date -r "$$dir" "+%Y-%m-%d %H:%M:%S" 2>/dev/null || stat -c %y "$$dir" 2>/dev/null | cut -c1-19); \
		flags=""; \
		[ -f "$$dir/checkpoints/best.pt"  ] && flags="$$flags best"; \
		[ -f "$$dir/checkpoints/final.pt" ] && flags="$$flags final"; \
		printf "  %s  %-12s  %s\n" "$$ts" "$$flags" "$$dir"; \
	done

# `make logs RUN=<run_id>` — tail the run's log file. RUN defaults to the
# latest run dir under outputs/runs/.
LATEST_RUN := $(shell ls -1td outputs/runs/*/ 2>/dev/null | head -n1)
logs: ## tail -f a run's log (RUN=<id> or latest)
	@dir="$(if $(RUN),outputs/runs/$(RUN),$(LATEST_RUN))"; \
	if [ -z "$$dir" ] || [ ! -d "$$dir" ]; then \
		echo "no run dir found (set RUN=<id> or run something first)"; exit 1; \
	fi; \
	logf=$$(ls -1t "$$dir"logs/*.log 2>/dev/null | head -n1); \
	if [ -z "$$logf" ]; then echo "no log file in $$dir"; exit 1; fi; \
	echo "tailing $$logf (ctrl-C to stop)"; \
	tail -f "$$logf"

wandb-check: ## verify a WandB credential is available
	@if [ -n "$$WANDB_API_KEY" ]; then \
		echo "wandb: OK — WANDB_API_KEY env var is set"; \
	elif [ -f "$$HOME/.netrc" ] && grep -q "machine api.wandb.ai" "$$HOME/.netrc" 2>/dev/null; then \
		echo "wandb: OK — credentials in ~/.netrc"; \
	elif uv run python -c "import wandb,sys; sys.exit(0 if wandb.api.api_key else 1)" 2>/dev/null; then \
		echo "wandb: OK — wandb-cli already authenticated"; \
	else \
		echo "wandb: NOT configured."; \
		echo ""; \
		echo "  set up ONE of:"; \
		echo "    interactive : uv run wandb login          # writes ~/.netrc"; \
		echo "    env var     : export WANDB_API_KEY=<key>  # CI / non-interactive"; \
		echo ""; \
		echo "  get the API key at https://wandb.ai/authorize"; \
		echo ""; \
		exit 1; \
	fi

clean: ## remove outputs/ and cache dirs
	rm -rf outputs/ .pytest_cache .mypy_cache .ruff_cache .coverage
	find . -name __pycache__ -type d -exec rm -rf {} +

# === Docker ===
DOCKER_IMAGE ?= dna_llm:latest
ARGS         ?=

docker-build: ## build dna_llm:latest CUDA training image
	DOCKER_BUILDKIT=1 docker build -t $(DOCKER_IMAGE) .

docker-run: ## docker run with --gpus all; ARGS="eval model=char ..." to override
	docker run --rm --gpus all \
	    -v $(CURDIR)/outputs:/app/outputs \
	    $(DOCKER_IMAGE) $(ARGS)

image: ## build + push GHCR image for the current branch (workflow_dispatch)
	@branch="$$(git rev-parse --abbrev-ref HEAD)"; \
	echo "==> dispatching build.yml on $$branch (tag will be sha-$$(git rev-parse --short HEAD))"; \
	gh workflow run build.yml --ref "$$branch"

# === Sweeps ===
# Ablation sweeps run as one Nebius Job per cell. Manifests live in
# configs/sweeps/. The container stays single-trial; orchestration is
# host-side via tools/sweep.py.
#   make sweep NAME=target_tokens ARGS=--dry-run
#   make sweep NAME=d_tok

sweep: ## NAME=<manifest> [ARGS=...] — submit one Nebius Job per sweep cell
	@if [ -z "$(NAME)" ]; then \
	    echo "usage: make sweep NAME=<manifest> [ARGS=--dry-run]"; \
	    echo "available manifests:"; \
	    ls -1 configs/sweeps/*.yaml 2>/dev/null | sed -E 's|.*/||; s|\.yaml$$||; s|^|  |' || echo "  (none)"; \
	    exit 1; \
	fi
	uv run python tools/sweep.py submit $(NAME) $(ARGS)
