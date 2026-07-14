from __future__ import annotations

import math
from typing import Any

import torch


# Loshchilov 2017 -- SGDR cosine annealing (loshchilov2017sgdr); linear warmup is standard practice.
class WarmupCosineSchedule:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_iters: int,
        total_iters: int,
        min_lr_ratio: float = 0.1,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_iters = max(1, warmup_iters)
        self.total_iters = total_iters
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self._step = 0

    def step(self) -> None:
        self._step += 1
        lr = self._lr(self._step)
        for group, base in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            group["lr"] = lr * base

    def get_last_lr(self) -> list[float]:
        return [g["lr"] for g in self.optimizer.param_groups]

    def _lr(self, step: int) -> float:
        if step <= self.warmup_iters:
            return step / self.warmup_iters
        progress = min(
            (step - self.warmup_iters) / max(1, self.total_iters - self.warmup_iters),
            1.0,
        )
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    def state_dict(self) -> dict[str, Any]:
        return {"step": self._step, "base_lrs": self.base_lrs}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._step = int(state["step"])
        self.base_lrs = list(state["base_lrs"])
