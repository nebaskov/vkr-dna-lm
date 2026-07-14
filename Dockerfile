# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# Multi-stage build for dna_llm — DNA language modeling training repo.
#
# Base image choice: torch 2.9.1 wheels (per uv.lock) depend on
# nvidia-cuda-runtime-cu12==12.8.90 / nvidia-cudnn-cu12==9.10.2.21, so we use
# the matching CUDA 12.8.1 cuDNN runtime image. We use *runtime* (not devel)
# to save ~2 GB; torch ships its own CUDA / cuDNN libs inside the wheel, so
# no system CUDA toolkit is required at runtime.
# ---------------------------------------------------------------------------

ARG CUDA_TAG=12.8.1-cudnn-runtime-ubuntu22.04
ARG UV_VERSION=0.5.11
ARG PYTHON_VERSION=3.10

# =============================================================================
# Stage 1 — builder: install uv, materialize a frozen venv from uv.lock.
# =============================================================================
FROM nvidia/cuda:${CUDA_TAG} AS builder

ARG UV_VERSION
ARG PYTHON_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=automatic \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_COMPILE_BYTECODE=1

# Minimal build deps. Python comes from uv's managed downloads, so we only need
# curl (for uv install), ca-certificates (TLS), and git (some deps pull from VCS).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
 && rm -rf /var/lib/apt/lists/*

# Pin uv to a known stable version.
ADD https://astral.sh/uv/${UV_VERSION}/install.sh /tmp/uv-install.sh
RUN sh /tmp/uv-install.sh && rm /tmp/uv-install.sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

# Resolve + install runtime deps only, leveraging BuildKit cache for uv's
# download cache (kept out of the final image).
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --python ${PYTHON_VERSION}

# Now bring in the rest of the source and install the project itself
# (editable-free; the package is just the local src tree).
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --python ${PYTHON_VERSION}

# =============================================================================
# Stage 2 — runtime: copy venv + sources, drop tooling, run as non-root.
# =============================================================================
FROM nvidia/cuda:${CUDA_TAG} AS runtime

ARG UV_VERSION

LABEL org.opencontainers.image.source="https://github.com/imak-lab-dna-llm/dna_llm" \
      org.opencontainers.image.title="dna_llm" \
      org.opencontainers.image.description="DNA language modeling training (Hydra + PyTorch + MLflow)." \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:/usr/local/bin:${PATH}" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Runtime essentials only. `tini` reaps zombies cleanly for long-running
# training jobs; `libgomp1` is required by numpy/scipy/torch CPU fallbacks.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        tini \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 1000 app \
 && useradd  --system --uid 1000 --gid app --create-home --shell /bin/bash app

# Bring in pinned uv so `uv run` works at runtime (entrypoint uses it).
COPY --from=builder /root/.local/bin/uv /usr/local/bin/uv
COPY --from=builder /root/.local/bin/uvx /usr/local/bin/uvx

WORKDIR /app

# Copy the materialized venv from the builder (already includes the project).
COPY --from=builder --chown=app:app /app/.venv /app/.venv

# Copy source. Anything excluded via .dockerignore (outputs/, tmp/, .git/,
# tests/, notebooks/) is already gone.
COPY --chown=app:app . /app

# Persisted run artifacts.
RUN mkdir -p /app/outputs && chown -R app:app /app/outputs

# Entrypoint dispatcher.
RUN chmod +x /app/entrypoint.sh

USER app

# Outputs and MLflow artifacts.
VOLUME ["/app/outputs"]
EXPOSE 5000

ENTRYPOINT ["/usr/bin/tini", "--", "/app/entrypoint.sh"]
CMD ["train"]
