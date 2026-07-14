"""Full fine-tuning trainer that drives one supervised loop per benchmark task.

# Schiff 2024 -- Caduceus per-task full FT protocol (schiff2024caduceus)

Reuses `trainers.vanilla.Trainer` as the per-task inner trainer so AMP, scheduler,
optimizer, and early-stopping machinery stays in one place. This trainer's job is
to (a) loop over `evaluator.tasks()`, (b) build a fresh `ClassifierHead` per task,
(c) drive the inner train loop, (d) evaluate the FT'd head on the test split,
(e) dump per-task checkpoints plus an aggregated `eval_results.json`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from evaluators.base import Evaluator
from loguru import logger
from models.base import Model
from models.heads import ClassifierHead
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data import DataLoader
from trackers.base import Tracker
from trackers.noop import Tracker as NoopTracker
from utils.finetune_data import FineTuneDataset, carve_val
from utils.results import dump_eval_results

from trainers.base import Trainer as BaseTrainer
from trainers.finetune.collator import Collator
from trainers.vanilla.trainer import Trainer as VanillaTrainer


def _normalize_config(cfg: Any) -> dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, DictConfig | ListConfig):
        out = OmegaConf.to_container(cfg, resolve=True)
        return cast(dict[str, Any], out) if isinstance(out, dict) else {}
    return cast(dict[str, Any], cfg) if isinstance(cfg, dict) else {}


@dataclass
class FineTuneConfig:
    max_epochs: int = 3
    batch_size: int = 32
    learning_rate: float = 1e-5
    head_learning_rate: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    val_split: float = 0.1
    early_stop_patience: int = 2
    early_stop_min_delta: float = 1e-4
    max_seq_length: int = 1024
    test_batch_size: int = 32
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    out_dir: str = "outputs/runs/ft"
    run_name: str | None = None
    run_tags: dict[str, str] = field(default_factory=dict)
    seed: int = 0


class Trainer(BaseTrainer):
    """Per-task FT trainer. Aggregates results in `<out_dir>/eval_results.json`."""

    def __init__(
        self,
        model: Model,
        evaluator: Evaluator,
        tracker: Tracker | None = None,
        device: str | torch.device | None = None,
        full_config: Any = None,
        model_name: str = "",
        benchmark: str = "",
        checkpoint: str | None = None,
        iter_num: int | None = None,
        **cfg_kwargs: Any,
    ) -> None:
        self.cfg = FineTuneConfig(**cfg_kwargs)
        self.full_config = _normalize_config(full_config)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.evaluator = evaluator
        self.tracker = tracker or NoopTracker()
        self.out_dir = Path(self.cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # Provenance fields for eval_results.json schema; passed by main.py from the
        # resolved Hydra context so reports can aggregate FT runs alongside eval runs.
        self.model_name = model_name
        self.benchmark = benchmark
        self.checkpoint = checkpoint
        self.iter_num = iter_num
        # Compat with BaseTrainer attribute contract — we don't use a single loader.
        self.train_loader: DataLoader[Any] = cast(DataLoader[Any], None)
        self.val_loader: DataLoader[Any] | None = None
        self._backbone_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def train(self, resume_from: str | None = None) -> None:
        if resume_from:
            raise NotImplementedError("FT trainer does not resume; rerun from pretrained ckpt.")
        self.model.log_summary()
        self.tracker.start_run(name=self.cfg.run_name, tags=self.cfg.run_tags)
        self._save_run_config()
        results: dict[str, float] = {}
        tasks = self.evaluator.tasks()
        logger.info(f"finetune: {len(tasks)} task(s)")
        for i, task in enumerate(tasks, 1):
            logger.info(f"[{i}/{len(tasks)}] {task.name}: start FT")
            t0 = time.perf_counter()
            try:
                task_metrics = self._finetune_one(task)
                for k, v in task_metrics.items():
                    results[f"{task.name}/{k}"] = v
                dt = time.perf_counter() - t0
                logger.info(f"[{i}/{len(tasks)}] {task.name}: done in {dt:.1f}s | {task_metrics}")
            except NotImplementedError as exc:
                logger.warning(f"[{i}/{len(tasks)}] {task.name}: skipped — {exc}")
            self.model.load_state_dict(self._backbone_state, strict=True)
        self._write_eval_results(results)
        self.tracker.log_metrics(results, step=0)
        self.tracker.finish()

    def _finetune_one(self, task: Any) -> dict[str, float]:
        train_records = task._load_split("train")
        try:
            test_records = task._load_split("test")
        except (KeyError, FileNotFoundError):
            test_records = task._load_split("validation")
        all_labels = [y for _, y in train_records] + [y for _, y in test_records]
        num_classes = max(all_labels) + 1
        train_records, val_records = carve_val(train_records, self.cfg.val_split, self.cfg.seed)
        logger.info(
            f"{task.name} | classes={num_classes} | "
            f"train={len(train_records)} val={len(val_records)} test={len(test_records)}"
        )

        d_backbone = int(self.model.d_backbone)  # type: ignore[arg-type]
        head = ClassifierHead(self.model, num_classes=num_classes, d_backbone=d_backbone).to(
            self.device
        )

        collator = Collator(
            self.model.tokenizer, max_seq_length=self.cfg.max_seq_length, device=self.device
        )
        train_loader: DataLoader[Any] = DataLoader(
            FineTuneDataset(train_records, self.cfg.max_seq_length),
            batch_size=self.cfg.batch_size,
            shuffle=True,
            collate_fn=collator,
        )
        val_loader: DataLoader[Any] = DataLoader(
            FineTuneDataset(val_records, self.cfg.max_seq_length),
            batch_size=self.cfg.batch_size,
            shuffle=False,
            collate_fn=collator,
        )

        iters_per_epoch = max(1, len(train_loader))
        max_iters = self.cfg.max_epochs * iters_per_epoch
        warmup_iters = max(1, int(self.cfg.warmup_ratio * max_iters))
        eval_interval = max(1, iters_per_epoch)
        task_out = self.out_dir / "tasks" / task.name
        inner = VanillaTrainer(
            model=cast(Model, head),
            train_loader=train_loader,
            val_loader=val_loader,
            tracker=NoopTracker(),
            device=self.device,
            full_config=None,
            max_iters=max_iters,
            warmup_iters=warmup_iters,
            learning_rate=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
            grad_accum_steps=1,
            max_grad_norm=self.cfg.max_grad_norm,
            eval_interval=eval_interval,
            save_interval=10**9,
            log_interval=max(1, eval_interval // 4),
            use_amp=self.cfg.use_amp,
            amp_dtype=self.cfg.amp_dtype,
            keep_top_k=1,
            early_stop_patience=self.cfg.early_stop_patience,
            early_stop_min_delta=self.cfg.early_stop_min_delta,
            out_dir=str(task_out),
            run_name=f"{self.cfg.run_name}/{task.name}",
        )
        # Replace optimizer: backbone at learning_rate, classifier head at head_learning_rate.
        wd = self.cfg.weight_decay
        bb_lr, head_lr = self.cfg.learning_rate, self.cfg.head_learning_rate
        bb_decay = [p for p in head.model.parameters() if p.requires_grad and p.dim() >= 2]
        bb_nodecay = [p for p in head.model.parameters() if p.requires_grad and p.dim() < 2]
        clf_params = [p for p in head.classifier.parameters() if p.requires_grad]
        inner.optimizer = torch.optim.AdamW(
            [
                {"params": bb_decay, "lr": bb_lr, "weight_decay": wd},
                {"params": bb_nodecay, "lr": bb_lr, "weight_decay": 0.0},
                {"params": clf_params, "lr": head_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
        )
        inner.scheduler = inner.scheduler.__class__(
            inner.optimizer,
            warmup_iters=warmup_iters,
            total_iters=max_iters,
            min_lr_ratio=inner.cfg.min_lr_ratio,
        )
        inner.train()

        test_metrics = self._evaluate_test(head, test_records, collator)
        self._save_task_ckpt(head, task.name, num_classes, test_metrics)
        return test_metrics

    @torch.no_grad()
    def _evaluate_test(
        self, head: ClassifierHead, test_records: list[tuple[str, int]], collator: Collator
    ) -> dict[str, float]:
        head.eval()
        loader = DataLoader(
            FineTuneDataset(test_records, self.cfg.max_seq_length),
            batch_size=self.cfg.test_batch_size,
            shuffle=False,
            collate_fn=collator,
        )
        all_logits: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []
        for batch in loader:
            logits, _, _ = head(batch["input_ids"], attention_mask=batch.get("attention_mask"))
            all_logits.append(logits.detach())
            all_labels.append(batch["labels"].detach())
        logits = torch.cat(all_logits)
        labels = torch.cat(all_labels)
        preds = logits.argmax(dim=-1)
        acc = float((preds == labels).float().mean())
        metrics = {"accuracy": acc}
        # CPU fallback: sklearn metrics over numpy at the end of evaluation.
        # MCC is the Nucleotide Transformer headline metric (dallatorre2024nucleotide);
        # accuracy + macro-F1 are the Genomic Benchmarks metrics (gresova2023genomic).
        from sklearn.metrics import f1_score, matthews_corrcoef

        y_true = labels.cpu().numpy()
        y_pred = preds.cpu().numpy()
        metrics["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        metrics["f1"] = float(f1_score(y_true, y_pred, average="macro"))
        if logits.shape[-1] == 2:
            from sklearn.metrics import roc_auc_score

            try:
                probs1 = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                metrics["auroc"] = float(roc_auc_score(y_true, probs1))
            except ValueError:
                pass
        return metrics

    def _save_task_ckpt(
        self,
        head: ClassifierHead,
        task_name: str,
        num_classes: int,
        test_metrics: dict[str, float],
    ) -> None:
        ckpt_dir = self.out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"best_{task_name}.pt"
        full_config = dict(self.full_config or {})
        full_config["finetune"] = {"task": task_name, "num_classes": num_classes}
        torch.save(
            {
                "iter_num": 0,
                "model": head.state_dict(),
                "test_metrics": test_metrics,
                "full_config": full_config,
                "task": task_name,
                "num_classes": num_classes,
            },
            path,
        )
        size_mb = path.stat().st_size / 1e6
        logger.info(f"FT ckpt → {path.name} ({size_mb:.1f} MB) | {test_metrics}")

    def _save_run_config(self) -> None:
        if not self.full_config:
            return
        import yaml

        path = self.out_dir / "config.yaml"
        path.write_text(yaml.safe_dump(self.full_config, sort_keys=False))
        logger.info(f"FT run config → {path}")

    def _write_eval_results(self, metrics: dict[str, float]) -> None:
        dump_eval_results(
            self.out_dir,
            run_id=str(self.full_config.get("run_id") or ""),
            model=self.model_name,
            benchmark=self.benchmark,
            checkpoint=self.checkpoint,
            iter_num=self.iter_num,
            metrics=metrics,
        )

    def validate(self) -> dict[str, float]:
        return {}

    def save_checkpoint(self, tag: str = "", is_best: bool = False) -> None:
        return None

    def load_checkpoint(self, path: str) -> int:
        raise NotImplementedError("FT trainer doesn't resume from a single checkpoint.")
