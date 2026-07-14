# Stateless Nebius Runs

Sibling to [`ABLATIONS_STATELESS_PLAN.md`](ABLATIONS_STATELESS_PLAN.md) —
that doc says **what** the open items are; this one says **how** to
fire them on Nebius AI Jobs without relying on any warm VM state.

See also: AGENTS.md §29 (stateless cloud runs).

## Preconditions

1. **Image must exist on GHCR for the SHA you want to run.**
   `master` is auto-built; every other branch is on-demand. From the
   branch you want to ship, run `make image` (= `gh workflow run
   build.yml --ref <branch>`) and wait for the "training image" job
   to finish. The resulting tag is
   `ghcr.io/imak-lab-dna-llm/dna_llm:sha-<short>`. `:latest` is
   master-only. The build.yml has no branch list beyond master —
   that's intentional: dispatch is the source of truth for which
   non-master SHAs got pushed.

2. **Registry creds in MysteryBox.** The GHCR repo is private; the
   Job needs a GitHub PAT with `read:packages`. Store as MysteryBox
   secret `GHCR_USERNAME` + `GHCR_PASSWORD` (or one combined
   `GHCR_DOCKERCONFIGJSON`) and pass via
   `--registry-secret <selector>`.

3. **S3 creds in MysteryBox.** For read-only `s3://glm` mounts, the
   access key from `nebius iam v2 access-key list` is sufficient.
   Stored as MysteryBox secret `AWS_S3_GLM_RO` with payload
   `{aws_access_key_id, aws_secret_access_key}`. Reference in the
   volume mount as `:default@AWS_S3_GLM_RO`.

   If you also want artifact upload, create a separate write-capable
   key and store it as `AWS_S3_GLM_RW`; mount it as a second `--volume
   s3://glm:/mnt/glm-write:rw:default@AWS_S3_GLM_RW`.

4. **Nebius CLI logged in.** `nebius profile list` must show your
   profile (active in this checkout: `nebaskov`). The relevant
   service is `nebius ai job` (not `nebius compute job`).

## Pick the right platform

`nebius compute platform list` shows the menu. The minimum useful
presets:

| Workload | Platform | Preset |
|---|---|---|
| CPU-only inference / data prep | `cpu-d3` | `4vcpu-16gb` |
| Single-GPU MLM training | `gpu-h100-sxm` | `1gpu-16vcpu-200gb` |
| L40S sandbox | `gpu-l40s-d` | `1gpu-16vcpu-96gb` |

Rule of thumb: if the experiment does not call `cuda` it does not get
a GPU. `tools/span_analysis.py` already falls back to CPU when
`torch.cuda.is_available()` is False — perfect for `cpu-d3`.

## A3 — biological boundary analysis (CPU-only, ready to fire)

A3 is the highest-defensibility-per-hour open item and **does not
need a GPU**: it loads the A1.0 checkpoint, tokenizes one chromosome
in 8192-bp windows, joins span coordinates against the annotations
TSV, and prints length-by-label stats. ~30 min on 8 vCPU.

Inputs already on S3:
- ckpt: `s3://glm/checkpoints/nishirokiy/outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42/`
- annotations: `s3://glm/checkpoints/nishirokiy/outputs/data/annotations/spans_annotations.tsv`
- FASTA (chr8 only): `s3://glm/benchmarks/bend/data/genomes/GRCh38.primary_assembly.genome.fa`

Rendered command:

```bash
nebius ai job create \
  --name dna-llm-a3-span-analysis \
  --image ghcr.io/imak-lab-dna-llm/dna_llm:sha-768bedb \
  --platform cpu-d3 \
  --preset 8vcpu-32gb \
  --disk-size 50Gi \
  --timeout 2h \
  --volume s3://glm:/mnt/glm:ro:default@AWS_S3_GLM_RO \
  --registry-secret GHCR_DOCKERCONFIGJSON \
  --container-command /bin/bash \
  --args '-lc "uv run python tools/span_analysis.py \
    --run /mnt/glm/checkpoints/nishirokiy/outputs/runs/2026-05-26_21-08-04_recursive_aux0__seed42 \
    --fasta /mnt/glm/benchmarks/bend/data/genomes/GRCh38.primary_assembly.genome.fa \
    --annotations /mnt/glm/checkpoints/nishirokiy/outputs/data/annotations/spans_annotations.tsv \
    --label_pair PLS dELS \
    --out /app/outputs/runs/$(date +%Y-%m-%d_%H-%M-%S)_a3_span/"'
```

Notes:
- `--container-command /bin/bash --args '-lc "…"'` overrides
  `entrypoint.sh` so we don't go through `train/eval/finetune` mode
  dispatch. The script writes plots + TSVs to `/app/outputs/` inside
  the container.
- To get the artifacts back, either pipe them through a second
  rw-mounted bucket (`AWS_S3_GLM_RW`) or extend the script to
  `aws s3 cp` to a known prefix at exit.

## A4 — `ddp_mode` sweep (GPU, three cells)

Existing manifest: `configs/sweeps/ddp_mode.yaml`. Submit via:

```bash
PYTHONPATH=. uv run python tools/sweep.py submit ddp_mode \
  --image ghcr.io/imak-lab-dna-llm/dna_llm:sha-768bedb
```

This prints three rendered `nebius ai job create` commands (see
`tests/test_sweep_cli.py` for the contract). Each one is `gpu-h100-sxm
1gpu-16vcpu-200gb`, ~6 h wall, run in parallel for ~6 h total.

## A2 — BPE baseline (single GPU job, ~5 h)

Direct job, no sweep manifest:

```bash
nebius ai job create \
  --name dna-llm-a2-bpe-baseline \
  --image ghcr.io/imak-lab-dna-llm/dna_llm:sha-768bedb \
  --platform gpu-h100-sxm \
  --preset 1gpu-16vcpu-200gb \
  --timeout 8h \
  --volume s3://glm:/mnt/glm:ro:default@AWS_S3_GLM_RO \
  --registry-secret GHCR_DOCKERCONFIGJSON \
  --env CELL_TAG=abl_bpe \
  --env ABLATION_NAME=bpe_baseline \
  --env-secret MLFLOW_TRACKING_URI=MLFLOW_TRACKING_URI \
  --env-secret MLFLOW_ARTIFACT_ROOT=MLFLOW_ARTIFACT_ROOT \
  --env-secret MLFLOW_S3_ENDPOINT_URL=MLFLOW_S3_ENDPOINT_URL \
  --env-secret AWS_ACCESS_KEY_ID=AWS_ACCESS_KEY_ID \
  --env-secret AWS_SECRET_ACCESS_KEY=AWS_SECRET_ACCESS_KEY \
  --args 'train +experiment=ablation_bpe_baseline data.data_dir=/mnt/glm/checkpoints/nishirokiy/outputs/data/chm13'
```

## DVC: skip it

Q: should we put the artifacts under DVC now that we're stateless?

A: no, the friction outweighs the benefit for this repo. Specifically:

- **The data plane is already content-addressed by run_id.** Every
  artifact lives at `s3://glm/checkpoints/<user>/outputs/runs/<run_id>/…`.
  `run_id` is `${now:%Y-%m-%d}_${now:%H-%M-%S}_${model}` — globally
  unique, baked into the loguru sink, the tmux name, the MLflow run
  name, and the Hydra `run.dir`. That's what DVC would synthesise via
  `dvc.lock`, just with an extra YAML.
- **MLflow already indexes the runs.** The sqlite db at
  `s3://glm/checkpoints/<user>/outputs/mlflow/db.sqlite` maps
  `run_id ↔ params/metrics/artifact-path`. DVC's experiment table
  would duplicate that.
- **The corpus is read-only and well-versioned upstream.** CHM13 v2.0
  is one file, identified by its release; annotations TSV is built
  once from ENCODE + BEND cCREs which already cite the bibkeys. There
  are no "many small datasets" for DVC to shine on.
- **Checkpoints are large but few.** ~444 MB × ~30 runs = 13 GB. The
  bucket has 5 TB quota and already holds 298 GB. mc/aws-sync handles
  this fine; DVC adds 1 dvc.lock per file.
- **The team is small.** DVC's lineage UI helps multi-person teams
  rediscover what other people produced. We have one MLflow UI
  (`make mlflow`) and one S3 prefix per user.

When DVC would start to pay off: if we end up curating multiple
*input* datasets (multi-species corpora, multiple annotation
revisions) that need pinned versions per training run. At that point,
add DVC for the **inputs only** (`data/`), keep MLflow + S3 as the
**output** layer. Don't try to DVC the checkpoints — that's the
artifact store's job.

## Checklist before firing a Job

- [ ] `git push origin abl` and confirm
      `ghcr.io/imak-lab-dna-llm/dna_llm:sha-<short>` exists.
- [ ] MysteryBox secrets `GHCR_DOCKERCONFIGJSON`, `AWS_S3_GLM_RO`,
      and (for GPU runs) the `MLFLOW_*`/`AWS_*` set are wired in your
      Nebius project.
- [ ] `--platform cpu-d3` for inference-only work; GPU only when the
      run does a `cuda` forward at scale.
- [ ] Outputs land inside the container at `/app/outputs/`; add a
      sync-on-exit step (rw mount or `aws s3 cp` shutdown trap) if
      you want them to survive Job termination.
