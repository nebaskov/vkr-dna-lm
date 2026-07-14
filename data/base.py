from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from torch.utils.data import Dataset as TorchDataset


class Dataset(TorchDataset[str], ABC):
    """Sequence dataset of fixed-length string samples.

    Concrete subclasses materialize raw text on disk into either an
    indexable corpus (`__len__` / `__getitem__`) or a stream
    (`stream_samples`). Both APIs MUST be supported.
    """

    @abstractmethod
    def load(self) -> None:
        """Read the corpus from disk and prepare any internal indices."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of indexable samples after `load`."""

    @abstractmethod
    def __getitem__(self, idx: int) -> str:
        """Return the sample at `idx`.

        Args:
            idx: zero-based sample index.

        Raises:
            IndexError: when `idx` is out of range.
            RuntimeError: when called before `load`.
        """

    @abstractmethod
    def stream_samples(self) -> Iterator[str]:
        """Yield samples lazily without holding the full corpus in memory."""
