from __future__ import annotations

from abc import ABC, abstractmethod

from models.base import Model
from torch.utils.data import DataLoader
from trackers.base import Tracker


class Trainer(ABC):
    """Drives the training loop and emits checkpoints + tracker metrics.

    Concrete trainers may be vanilla PyTorch loops or Lightning
    adapters; both expose this surface so `main.py` swaps them via
    Hydra without conditional logic.

    Attributes:
        model: the model being trained.
        train_loader: training data loader.
        val_loader: optional validation loader.
        tracker: experiment tracker (defaults to no-op).
    """

    model: Model
    train_loader: DataLoader[str]
    val_loader: DataLoader[str] | None
    tracker: Tracker

    @abstractmethod
    def train(self, resume_from: str | None = None) -> None:
        """Run the training loop until `max_iters`.

        Args:
            resume_from: optional checkpoint path; resumes iteration
                count, optimizer state, and scheduler state.
        """

    @abstractmethod
    def validate(self) -> dict[str, float]:
        """Run one validation pass and return scalar metrics."""

    @abstractmethod
    def save_checkpoint(self, tag: str = "", is_best: bool = False) -> None:
        """Write a checkpoint to `out_dir/checkpoints/<tag>.pt`.

        Args:
            tag: filename stem; defaults to `ckpt`.
            is_best: also publish the artifact under `best/` via the tracker.
        """

    @abstractmethod
    def load_checkpoint(self, path: str) -> int:
        """Restore state from `path` and return the resumed iteration count."""
