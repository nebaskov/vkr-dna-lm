from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import torch
from evaluators.base import Evaluator, Task
from models.base import Model as BaseModel
from models.recursive import Model, Tokenizer
from trackers.noop import Tracker as NoopTracker
from trainers.finetune import Collator, Trainer


class _StubTask(Task):
    """Minimal task: in-memory train/test splits, binary classification."""

    name: ClassVar[str] = "stub_task"

    def _load_split(self, split: str) -> list[tuple[str, int]]:
        # tiny synthetic: 'A...A' → 0, 'T...T' → 1
        n = 32 if split == "train" else 16
        records: list[tuple[str, int]] = []
        for i in range(n):
            seq = ("A" * 32) if i % 2 == 0 else ("T" * 32)
            label = 0 if seq.startswith("A") else 1
            records.append((seq, label))
        return records

    def evaluate(self, model: BaseModel) -> dict[str, float]:
        return {}


class _StubEvaluator(Evaluator):
    def download(self) -> None:
        return None

    def prepare(self) -> None:
        return None

    def tasks(self) -> list[Task]:
        return [_StubTask()]


def _small_model() -> Model:
    tok = Tokenizer(
        d_tok=16, d_s=8, max_merge_ratio=0.30, target_tokens=16, max_len=32, window_size=32
    )
    return Model(tokenizer=tok, d_backbone=16, n_layer=1, n_head=2, max_len=32)


def test_finetune_runs_and_writes_ckpt(tmp_path: Path) -> None:
    """End-to-end: FT loop completes, writes per-task ckpt + aggregated eval_results.json."""
    model = _small_model()
    evaluator = _StubEvaluator()
    trainer = Trainer(
        model=model,
        evaluator=evaluator,
        tracker=NoopTracker(),
        device="cpu",
        full_config={"model": {"_target_": "test"}},
        max_epochs=1,
        batch_size=8,
        max_seq_length=32,
        val_split=0.25,
        early_stop_patience=0,
        use_amp=False,
        out_dir=str(tmp_path),
        run_name="test_ft",
    )
    trainer.train()
    assert (tmp_path / "checkpoints" / "best_stub_task.pt").exists()
    results_path = tmp_path / "eval_results.json"
    assert results_path.exists()
    import json

    payload = json.loads(results_path.read_text())
    assert "stub_task/accuracy" in payload["metrics"]
    # MCC (Nucleotide Transformer headline metric) + macro-F1 are always emitted.
    assert "stub_task/mcc" in payload["metrics"]
    assert "stub_task/f1" in payload["metrics"]
    # The FT writer now shares the eval schema (utils.results.dump_eval_results) so
    # `make report` can aggregate FT runs alongside `mode=eval` runs.
    for key in ("run_id", "model", "benchmark", "checkpoint", "iter_num", "timestamp"):
        assert key in payload


def test_finetune_ckpt_carries_finetune_block(tmp_path: Path) -> None:
    model = _small_model()
    trainer = Trainer(
        model=model,
        evaluator=_StubEvaluator(),
        tracker=NoopTracker(),
        device="cpu",
        full_config={"model": {"_target_": "test"}},
        max_epochs=1,
        batch_size=8,
        max_seq_length=32,
        val_split=0.25,
        use_amp=False,
        out_dir=str(tmp_path),
        run_name="test_ft2",
    )
    trainer.train()
    state = torch.load(tmp_path / "checkpoints" / "best_stub_task.pt", weights_only=False)
    assert state["full_config"]["finetune"]["task"] == "stub_task"
    assert state["full_config"]["finetune"]["num_classes"] == 2
    assert state["task"] == "stub_task"
    assert "test_metrics" in state
    assert {"accuracy", "mcc", "f1"} <= set(state["test_metrics"])


def test_collator_shapes() -> None:
    model = _small_model()
    coll = Collator(model.tokenizer, max_seq_length=16, device="cpu")
    batch = coll([("ACGT", 0), ("TTAACCGG", 1)])
    assert batch["input_ids"].shape == (2, 8)
    assert batch["labels"].tolist() == [0, 1]
    assert batch["attention_mask"].dtype == torch.bool
