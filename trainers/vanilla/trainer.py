from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
import yaml
from loguru import logger
from models.base import Model
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data import DataLoader
from trackers.base import Tracker
from trackers.noop import Tracker as NoopTracker

from trainers.base import Trainer as BaseTrainer
from trainers.vanilla.schedule import WarmupCosineSchedule


def _normalize_config(cfg: Any) -> dict[str, Any]:
    """Coerce Hydra/OmegaConf nodes to plain dicts so yaml.safe_dump can handle them."""
    if cfg is None:
        return {}
    if isinstance(cfg, DictConfig | ListConfig):
        out = OmegaConf.to_container(cfg, resolve=True)
        return cast(dict[str, Any], out) if isinstance(out, dict) else {}
    return cast(dict[str, Any], cfg) if isinstance(cfg, dict) else {}


@dataclass
class TrainConfig:
    max_iters: int = 1000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_iters: int = 0
    min_lr_ratio: float = 0.1
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    eval_interval: int = 500
    save_interval: int = 1000
    log_interval: int = 100
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    early_stop_patience: int = 0
    early_stop_min_delta: float = 1e-4
    keep_top_k: int = 3
    out_dir: str = "outputs/runs/default"
    aux_loss_weight: float = 0.0
    run_name: str | None = None
    run_tags: dict[str, str] = field(default_factory=dict)


class Trainer(BaseTrainer):
    def __init__(
        self,
        model: Model,
        train_loader: DataLoader[str],
        val_loader: DataLoader[str] | None = None,
        tracker: Tracker | None = None,
        device: str | torch.device | None = None,
        full_config: Any = None,
        **cfg_kwargs: Any,
    ) -> None:
        self.cfg = TrainConfig(**cfg_kwargs)
        self.full_config = _normalize_config(full_config)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tracker = tracker or NoopTracker()
        self.optimizer = self._build_optimizer()
        self.scheduler = WarmupCosineSchedule(
            self.optimizer,
            warmup_iters=self.cfg.warmup_iters,
            total_iters=self.cfg.max_iters,
            min_lr_ratio=self.cfg.min_lr_ratio,
        )
        self.scaler = torch.amp.GradScaler(  # type: ignore[attr-defined]
            "cuda", enabled=self.cfg.use_amp and self.cfg.amp_dtype == "float16"
        )
        self.iter_num = 0
        self.best_val_loss = float("inf")
        self._stop_counter = 0
        self._stopped_early = False
        self.out_dir = Path(self.cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # Loshchilov 2019 -- AdamW decoupled weight decay (loshchilov2019adamw).
    # Bias / LayerNorm params get no decay; matrix params do.
    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay: list[torch.nn.Parameter] = []
        no_decay: list[torch.nn.Parameter] = []
        for p in self.model.parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": self.cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=self.cfg.learning_rate, betas=(0.9, 0.95))

    # Micikevicius 2018 -- mixed-precision training (micikevicius2018amp).
    def _amp_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.cfg.amp_dtype == "bfloat16" else torch.float16

    def _step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        labels = batch["labels"].to(self.device, non_blocking=True)
        conservation = batch.get("conservation")
        if conservation is not None:
            conservation = conservation.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type, dtype=self._amp_dtype(), enabled=self.cfg.use_amp
        ):
            extra = {"conservation": conservation} if conservation is not None else {}
            _, loss, info = self.model(input_ids, labels=labels, **extra)
        if loss is None:
            raise RuntimeError("Model returned no loss; check labels")
        total = loss
        aux = info.get("aux_loss")
        if aux is not None and self.cfg.aux_loss_weight > 0:
            total = total + self.cfg.aux_loss_weight * aux
        scaled = total / self.cfg.grad_accum_steps
        self.scaler.scale(scaled).backward()
        n_masked = int((labels != -100).sum().detach())
        n_tokens = int(labels.numel())
        return {
            "loss": float(loss.detach()),
            "aux_loss": float(aux.detach()) if aux is not None else 0.0,
            "n_masked": float(n_masked),
            "n_tokens": float(n_tokens),
        }

    def _optimizer_step(self) -> float:
        self.scaler.unscale_(self.optimizer)
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return grad_norm

    def _log_run_header(self) -> None:
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        try:
            n_batches = len(self.train_loader)
        except TypeError:
            n_batches = -1
        logger.info("=" * 70)
        logger.info(f"device          : {self.device}")
        logger.info(f"model params    : {n_params / 1e6:.2f}M trainable")
        logger.info(f"batches/epoch   : {n_batches if n_batches >= 0 else 'streaming'}")
        logger.info(f"max_iters       : {self.cfg.max_iters}")
        logger.info(f"grad_accum      : {self.cfg.grad_accum_steps}")
        logger.info(f"effective_lr    : {self.cfg.learning_rate}")
        logger.info(f"warmup_iters    : {self.cfg.warmup_iters}")
        logger.info(f"AMP             : {self.cfg.use_amp} ({self.cfg.amp_dtype})")
        logger.info(f"out_dir         : {self.out_dir}")
        logger.info("=" * 70)

    def _save_run_config(self) -> None:
        """Dump the resolved Hydra config alongside the checkpoints, once at start."""
        if not self.full_config:
            return
        path = self.out_dir / "config.yaml"
        path.write_text(yaml.safe_dump(self.full_config, sort_keys=False))
        logger.info(f"run config → {path}")

    def train(self, resume_from: str | None = None) -> None:
        self.model.log_summary()
        if resume_from:
            self.iter_num = self.load_checkpoint(resume_from)
            logger.info(f"resumed from {resume_from} at iter={self.iter_num}")
        self._log_run_header()
        self._save_run_config()
        self.tracker.start_run(name=self.cfg.run_name, tags=self.cfg.run_tags)
        self.model.train()

        loader = iter(self.train_loader)
        t_start = time.time()
        t0 = time.time()
        last_grad_norm = 0.0
        accum: list[dict[str, float]] = []
        log_accum: list[dict[str, float]] = []

        while self.iter_num < self.cfg.max_iters and not self._stopped_early:
            try:
                batch = next(loader)
            except StopIteration:
                loader = iter(self.train_loader)
                batch = next(loader)
            step_result = self._step(batch)
            accum.append(step_result)
            log_accum.append(step_result)

            if len(accum) == self.cfg.grad_accum_steps:
                last_grad_norm = self._optimizer_step()
                self.iter_num += 1
                if self.iter_num % self.cfg.log_interval == 0:
                    self._log_step(log_accum, t0, t_start, last_grad_norm)
                    t0 = time.time()
                    log_accum = []
                if self.val_loader and self.iter_num % self.cfg.eval_interval == 0:
                    self._run_eval()
                if self.iter_num % self.cfg.save_interval == 0:
                    self.save_checkpoint(tag=f"iter_{self.iter_num:06d}")
                accum = []

        # Flush partial accumulation to avoid silently dropping gradients.
        # Skip on early stop — we deliberately halted, no need for one more step.
        if accum and not self._stopped_early and self.iter_num < self.cfg.max_iters:
            last_grad_norm = self._optimizer_step()
            self.iter_num += 1
            self._log_step(log_accum or accum, t0, t_start, last_grad_norm)
            accum = []

        if not self._stopped_early:
            self.save_checkpoint(tag="final", is_best=False)
        self.tracker.finish()
        elapsed = time.time() - t_start
        logger.info(
            f"training done | iters={self.iter_num} | "
            f"elapsed={elapsed:.1f}s | best_val={self.best_val_loss:.4f}"
        )

    def _log_step(
        self, accum: list[dict[str, float]], t0: float, t_start: float, grad_norm: float
    ) -> None:
        n = len(accum)
        loss = sum(a["loss"] for a in accum) / n
        aux = sum(a["aux_loss"] for a in accum) / n
        n_tokens = sum(a["n_tokens"] for a in accum)
        n_masked = sum(a["n_masked"] for a in accum)
        elapsed = max(time.time() - t0, 1e-6)
        total_elapsed = time.time() - t_start
        lr = self.scheduler.get_last_lr()[0]
        tok_per_s = n_tokens / elapsed
        it_per_s = self.cfg.log_interval / elapsed
        remaining = (self.cfg.max_iters - self.iter_num) / max(it_per_s, 1e-6)
        mask_rate = n_masked / max(n_tokens, 1)
        logger.info(
            f"iter {self.iter_num:>7}/{self.cfg.max_iters} "
            f"| loss {loss:.4f} | aux {aux:.4f} "
            f"| lr {lr:.2e} | gnorm {grad_norm:.2f} "
            f"| mask {mask_rate:.1%} "
            f"| {it_per_s:.1f} it/s ({tok_per_s / 1e3:.1f}k tok/s) "
            f"| ETA {remaining / 60:.1f}m | wall {total_elapsed / 60:.1f}m"
        )
        self.tracker.log_metrics(
            {
                "train/loss": loss,
                "train/aux_loss": aux,
                "train/lr": lr,
                "train/grad_norm": grad_norm,
                "train/mask_rate": mask_rate,
                "train/tokens_per_s": tok_per_s,
                "train/iters_per_s": it_per_s,
            },
            step=self.iter_num,
        )

    def _run_eval(self) -> None:
        t = time.time()
        metrics = self.validate()
        elapsed = time.time() - t
        self.tracker.log_metrics(metrics, step=self.iter_num)
        val = metrics.get("val/loss", float("inf"))
        ppl = metrics.get("val/perplexity", float("inf"))
        delta = val - self.best_val_loss if self.best_val_loss != float("inf") else 0.0
        marker = " ← new best" if val + self.cfg.early_stop_min_delta < self.best_val_loss else ""
        logger.info(
            f"eval iter={self.iter_num} | val_loss={val:.4f} "
            f"(Δ={delta:+.4f}) | ppl={ppl:.2f} | {elapsed:.1f}s{marker}"
        )
        if val + self.cfg.early_stop_min_delta < self.best_val_loss:
            self.best_val_loss = val
            self._stop_counter = 0
            self.save_checkpoint(tag="best", is_best=True)
        else:
            self._stop_counter += 1
            if self.cfg.early_stop_patience and self._stop_counter >= self.cfg.early_stop_patience:
                logger.info(f"early stopping at iter={self.iter_num} (no improvement)")
                self._stopped_early = True

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.eval()
        total, count = 0.0, 0
        for batch in self.val_loader:
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            conservation = batch.get("conservation")
            if conservation is not None:
                conservation = conservation.to(self.device, non_blocking=True)
            extra = {"conservation": conservation} if conservation is not None else {}
            _, loss, _ = self.model(input_ids, labels=labels, **extra)
            if loss is not None:
                total += float(loss.detach())
                count += 1
        self.model.train()
        avg = total / max(count, 1)
        return {"val/loss": avg, "val/perplexity": float(torch.exp(torch.tensor(avg)))}

    def save_checkpoint(self, tag: str = "", is_best: bool = False) -> None:
        ckpt_dir = self.out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"{tag or 'ckpt'}.pt"
        torch.save(
            {
                "iter_num": self.iter_num,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "best_val_loss": self.best_val_loss,
                "cfg": self.cfg.__dict__,
                "full_config": self.full_config,
            },
            path,
        )
        size_mb = path.stat().st_size / 1e6
        marker = " (best)" if is_best else ""
        logger.info(f"checkpoint → {path.name} ({size_mb:.1f} MB){marker}")
        if is_best:
            self.tracker.log_artifact(path, subdir="checkpoints/best")
        self._prune_checkpoints(ckpt_dir)

    def _prune_checkpoints(self, ckpt_dir: Path) -> None:
        ckpts = sorted(ckpt_dir.glob("iter_*.pt"), key=lambda p: p.stat().st_mtime)
        for old in ckpts[: -self.cfg.keep_top_k]:
            old.unlink()

    def load_checkpoint(self, path: str) -> int:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.best_val_loss = state.get("best_val_loss", float("inf"))
        return int(state.get("iter_num", 0))
