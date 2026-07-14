from __future__ import annotations

from typing import Any

import lightning as pl
import torch
from models.base import Model
from torch import Tensor


class LitModule(pl.LightningModule):
    def __init__(
        self,
        model: Model,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.1,
        warmup_iters: int = 0,
        total_iters: int = 1000,
        min_lr_ratio: float = 0.1,
        aux_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_iters = warmup_iters
        self.total_iters = total_iters
        self.min_lr_ratio = min_lr_ratio
        self.aux_loss_weight = aux_loss_weight
        self.save_hyperparameters(ignore=["model"])

    def _step(self, batch: dict[str, Tensor], stage: str) -> Tensor:
        _, loss, info = self.model(batch["input_ids"], labels=batch["labels"])
        if loss is None:
            raise RuntimeError("Model returned no loss")
        aux = info.get("aux_loss")
        total = loss
        if aux is not None and self.aux_loss_weight > 0:
            total = total + self.aux_loss_weight * aux
            self.log(f"{stage}/aux_loss", aux, prog_bar=False, on_step=True, on_epoch=False)
        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        return total  # type: ignore[no-any-return]

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:
        return self._step(batch, "val")

    def configure_optimizers(self) -> Any:
        decay: list[torch.nn.Parameter] = []
        no_decay: list[torch.nn.Parameter] = []
        for p in self.model.parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        opt = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.learning_rate,
            betas=(0.9, 0.95),
        )
        from trainers.vanilla.schedule import WarmupCosineSchedule

        sched = WarmupCosineSchedule(opt, self.warmup_iters, self.total_iters, self.min_lr_ratio)
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": _LightningSchedulerAdapter(sched),
                "interval": "step",
            },
        }


class _LightningSchedulerAdapter:
    def __init__(self, sched: Any) -> None:
        self._sched = sched

    # Lightning may pass `epoch` or `step` depending on `interval`; our schedule is
    # always step-based so we ignore the args and step once per call.
    def step(self, *_: Any, **__: Any) -> None:
        self._sched.step()

    def get_last_lr(self) -> list[float]:
        return self._sched.get_last_lr()  # type: ignore[no-any-return]

    def state_dict(self) -> dict[str, Any]:
        return self._sched.state_dict()  # type: ignore[no-any-return]

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._sched.load_state_dict(state)
