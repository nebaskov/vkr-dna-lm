from __future__ import annotations

from pathlib import Path
from typing import Any

import lightning as pl
import torch
import yaml
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from models.base import Model
from torch.utils.data import DataLoader
from trackers.base import Tracker
from trackers.noop import Tracker as NoopTracker

from trainers.base import Trainer as BaseTrainer
from trainers.lightning.module import LitModule


class Trainer(BaseTrainer):
    def __init__(
        self,
        model: Model,
        train_loader: DataLoader[str],
        val_loader: DataLoader[str] | None = None,
        tracker: Tracker | None = None,
        max_iters: int = 1000,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.1,
        warmup_iters: int = 0,
        min_lr_ratio: float = 0.1,
        aux_loss_weight: float = 0.0,
        precision: str = "bf16-mixed",
        accelerator: str = "auto",
        devices: int | str = "auto",
        out_dir: str = "outputs/runs/lightning",
        accumulate_grad_batches: int = 1,
        early_stop_patience: int = 0,
        early_stop_min_delta: float = 1e-4,
        keep_top_k: int = 3,
        run_name: str | None = None,
        full_config: Any = None,
    ) -> None:
        from trainers.vanilla.trainer import _normalize_config

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tracker = tracker or NoopTracker()
        self.run_name = run_name
        self.full_config = _normalize_config(full_config)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.full_config:
            (self.out_dir / "config.yaml").write_text(
                yaml.safe_dump(self.full_config, sort_keys=False)
            )
        self._lit = LitModule(
            model=model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_iters=warmup_iters,
            total_iters=max_iters,
            min_lr_ratio=min_lr_ratio,
            aux_loss_weight=aux_loss_weight,
        )
        callbacks: list[pl.Callback] = [
            ModelCheckpoint(
                dirpath=str(self.out_dir / "checkpoints"),
                filename="iter_{step:06d}",
                monitor="val/loss" if val_loader is not None else None,
                mode="min",
                save_top_k=keep_top_k if val_loader is not None else 1,
                save_last=True,
                auto_insert_metric_name=False,
            )
        ]
        if early_stop_patience > 0 and val_loader is not None:
            callbacks.append(
                EarlyStopping(
                    monitor="val/loss",
                    patience=early_stop_patience,
                    min_delta=early_stop_min_delta,
                    mode="min",
                    strict=False,
                )
            )
        self._pl_trainer = pl.Trainer(
            max_steps=max_iters,
            precision=precision,  # type: ignore[arg-type]
            accelerator=accelerator,
            devices=devices,
            default_root_dir=str(self.out_dir),
            accumulate_grad_batches=accumulate_grad_batches,
            callbacks=callbacks,
            enable_progress_bar=True,
            logger=False,
        )
        self.iter_num = 0

    def train(self, resume_from: str | None = None) -> None:
        self.model.log_summary()
        self.tracker.start_run(name=self.run_name)
        self._pl_trainer.fit(
            self._lit,
            train_dataloaders=self.train_loader,
            val_dataloaders=self.val_loader,
            ckpt_path=resume_from,
        )
        self.iter_num = int(getattr(self._pl_trainer, "global_step", 0))
        self.tracker.finish()

    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {}
        results = self._pl_trainer.validate(self._lit, dataloaders=self.val_loader)
        return {k: float(v) for r in results for k, v in r.items()}

    def save_checkpoint(self, tag: str = "", is_best: bool = False) -> None:
        path = self.out_dir / "checkpoints" / f"{tag or 'ckpt'}.ckpt"
        path.parent.mkdir(parents=True, exist_ok=True)
        self._pl_trainer.save_checkpoint(str(path))
        if is_best:
            self.tracker.log_artifact(path, subdir="checkpoints/best")

    def load_checkpoint(self, path: str) -> int:
        # CPU fallback: only the scalar `global_step` is read; tensors are discarded.
        # Actual model/optimizer restore is delegated to Lightning via `ckpt_path` in
        # `pl.Trainer.fit(...)`. Loading to CPU avoids a wasted host->device copy.
        state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        return int(state.get("global_step", 0))
