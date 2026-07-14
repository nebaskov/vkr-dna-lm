# syntax=docker/dockerfile:1.7
# Minimal MLflow tracking-server image.
#
# Deployment shape:
#   - Backend store : Nebius Managed PostgreSQL (URL via $MLFLOW_BACKEND_STORE_URI)
#   - Artifact root : Nebius S3 (URL via $MLFLOW_DEFAULT_ARTIFACT_ROOT)
#   - Secrets       : injected by Nebius's secret service at container start;
#                     no values live in this image.

ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Pinned to match the training-side mlflow major. Bump in lockstep.
ARG MLFLOW_VERSION=3.7.0
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir \
        "mlflow==${MLFLOW_VERSION}" \
        "psycopg[binary]>=3.2" \
        "boto3>=1.34"

EXPOSE 5000

# `mlflow db upgrade` is idempotent and brings a fresh postgres up to the
# current schema; missing this step is the #1 first-deploy gotcha.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:5000/health || exit 1

# Shell form so the env vars expand at runtime (the secret service binds
# them at container start, not build time).
ENTRYPOINT ["sh", "-c", "mlflow db upgrade \"$MLFLOW_BACKEND_STORE_URI\" \
    && exec mlflow server \
        --backend-store-uri \"$MLFLOW_BACKEND_STORE_URI\" \
        --default-artifact-root \"$MLFLOW_DEFAULT_ARTIFACT_ROOT\" \
        --host 0.0.0.0 --port 5000"]
