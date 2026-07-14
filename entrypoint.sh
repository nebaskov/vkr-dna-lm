#!/usr/bin/env bash
# entrypoint.sh — dispatch the first arg into the right Hydra mode.
#
# Usage (inside the image):
#   train      [hydra_overrides...]   -> uv run python main.py mode=train ...
#   eval       [hydra_overrides...]   -> uv run python main.py mode=eval ...
#   finetune   [hydra_overrides...]   -> uv run python main.py mode=finetune ...
#   shell                             -> exec bash
#   help                              -> print this help
#   <anything else>                   -> exec "$@" verbatim (full override)
#
# Pass no args -> Docker CMD default = "train".
#
# Sweeps run OUTSIDE the container: `uv run python tools/sweep.py submit ...`
# on the host enumerates cells and submits one Nebius Job per cell. The
# image stays single-trial.

set -euo pipefail

if [[ $# -eq 0 ]]; then
    set -- train
fi

cmd="$1"
shift

# Observability: surface the cell tag in container logs so the run identity
# is obvious before main.py even starts.
echo "==> entrypoint: cmd=${cmd} CELL_TAG=${CELL_TAG:-bare} ABLATION_NAME=${ABLATION_NAME:-bare}" >&2

case "${cmd}" in
    train|eval|finetune)
        exec uv run python main.py "mode=${cmd}" "$@"
        ;;
    shell|bash)
        exec /bin/bash "$@"
        ;;
    help|--help|-h)
        sed -n '2,16p' "$0"
        exit 0
        ;;
    *)
        # Full override — run whatever the caller passed verbatim.
        exec "${cmd}" "$@"
        ;;
esac
