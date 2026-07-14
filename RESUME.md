# RESUME — ablation session state

Session scratch for crash/ssh-drop recovery. **Not committed** (session
state, not a deliverable). Worktree: `.claude/worktrees/abl-runs`,
branch `abl`. Single H100, jobs serialised. As of 2026-06-01 ~22:00 UTC.

## Recover a dropped Claude session

```
# reconnect ssh, then:
claude --resume        # pick this session; restores the conversation
```
Compute keeps running regardless (all jobs nohup/setsid-detached). On
resume, re-arm monitors by tailing the logs below.

## Done + pushed (origin/abl)

| cell | result | commit |
|---|---|---|
| A2 BPE baseline | BPN **1.786** (bp/token 4.178), 42.48M, 15k iters | `1c60d74` |
| A3 bio (T3.1) | PLS spans shortest (mean 9.92), MWU p=1.9e-71 | `b13821d` |
| **T1.3 merge** | linear 1.742 < mlp_hadamard 1.756 BPN — linear wins | `0abdfa9` |
| **T1.1 ddp_mode** | ste 1.742 ≈ soft 1.743 ≪ hard_bce 1.753 — STE defended | `c56ce46` |
| **T2.3 max_levels** | TR knob: levels3 3.07 / ≈6 8 / levels9 30.8; loss∝compression | `c56ce46` |
| eval NT | promoter_all AUROC 0.642, H3K4me3 0.751 | `1c60d74` |
| eval GB | nontata_promoters AUROC 0.726 | `1c60d74` |
| eval BEND | chromatin 0.664, variant 0.571 | `1c60d74` |

Head-to-head BPN: **recursive 1.742 < BPE 1.786 < char 1.838**.
Results doc: `docs/ABLATIONS_RESULTS.md`. Tool fix:
`tools/span_analysis.py` (O(N²)→raster + npz cache), tests green.

## In flight

### T1.3 merge_kind=mlp_hadamard — RUNNING (GPU)
- run_id: `2026-06-01_22-20-51_recursive_merge_mlp`
- log: `/tmp/abl_logs/t13_merge_mlp.log`
- ckpt: `outputs/runs/2026-06-01_22-20-51_recursive_merge_mlp/checkpoints/best.pt`
- config: `+experiment=ablation_merge_kind +model.tokenizer.merge_kind=mlp_hadamard`
  (note: `+` prefix — key not in recursive struct) → aux=0, STE, bs16,
  lr3e-4, 15k, seed42, 38.76M params — **matches A1.0 (linear)**, direct
  linear-vs-MLP-Hadamard merge comparison.
- detached (setsid+nohup), survives ssh drop. ~6h.
- compare final best_val/BPN vs A1.0 BPN 1.742.

### DART-Eval — KILLED TWICE, deferred (cap bug)
- task1_motif_discovery DONE both runs: **acc 0.5465**.
- **BUG**: `task2_footprinting` ignores the motif-count cap — loops all
  **1443 motifs** (`max_samples` only caps samples *per* motif). 2nd run
  ran 13h, stuck mid-task2 (780/1443), blocking the ablation queue →
  killed.
- Re-run later **skipping task2** (or capping motif count):
```
cd /home/nishirokiy/dna_llm/.claude/worktrees/abl-runs
CELL_TAG=dart_cap setsid nohup uv run python main.py mode=eval model=recursive \
  checkpoint=2026-05-26_21-08-04_recursive_aux0__seed42 \
  evaluator=dart_eval evaluator.max_samples=2000 \
  'evaluator.task_names=[task1_motif_discovery,task3_peak_classification,task4_chromatin_activity,task5_variant_effect]' \
  run_id=eval_dart_recursive > /tmp/abl_logs/dart.log 2>&1 < /dev/null &
```
  (TODO: add a motif-count cap to task2_footprinting if it's needed.)

## Manual relaunch T1.3 (if lost)

```
cd /home/nishirokiy/dna_llm/.claude/worktrees/abl-runs
CELL_TAG=merge_mlp setsid nohup uv run python main.py \
  +experiment=ablation_merge_kind +model.tokenizer.merge_kind=mlp_hadamard \
  > /tmp/abl_logs/t13_merge_mlp.log 2>&1 < /dev/null &
```

### Ablation queue — DETACHED, runs after DART
- orchestrator: `/tmp/abl_logs/orchestrate_queue.sh` (pid 109762, ppid 1,
  setsid) → status `/tmp/abl_logs/orchestrate_queue.out`
- waits for DART json, then runs 4 cells serially (~24h), per-cell logs
  `/tmp/abl_logs/q_<tag>.log`:
  1. `ddp_soft`    — `+experiment=ablation_ddp_mode +model.tokenizer.ddp_mode=soft` (aux=0)
  2. `ddp_hardbce` — `... +model.tokenizer.ddp_mode=hard_bce trainer.aux_loss_weight=0.5`
  3. `levels3`     — `+experiment=ablation_max_levels model.tokenizer.max_levels_override=3`
  4. `levels9`     — `... max_levels_override=9`
- T1.1 ddp_mode: compare soft/hard_bce vs ste (=A1.0 1.742). hard_bce
  needs aux=0.5 (no STE gradient). T2.3 max_levels: compare 3/9 vs
  default ~6; log `info["n_tokens"]` (depth vs compression).
- all keys validated via `--cfg job` before launch.

## Next steps (still TODO)

1. DART capped: append 5-task results to `docs/ABLATIONS_RESULTS.md`, push.
2. Queue cells: write ddp_mode (T1.1) + max_levels (T2.3) verdicts, push.
3. (Thesis agent, CPU/prose, can run ∥ T1.3 GPU) training-curves figure,
   humanizer pass, conclusion update, citation audit.

## Plan refs
`ABLATIONS.md` (Tier 1–3 plan), `docs/ABLATIONS_RESULTS.md` (measured),
`docs/ABLATIONS_STATELESS_PLAN.md` (S3 layout + open items).
