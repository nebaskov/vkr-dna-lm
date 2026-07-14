"""Seed every RNG used by the training stack.

Bitwise reproducibility additionally requires `deterministic=True`, which
flips `torch.use_deterministic_algorithms(True)`. That carries a ~10-20%
speed hit and forces a deterministic cuBLAS workspace via the
`CUBLAS_WORKSPACE_CONFIG` env var (set here when the flag is on).
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch
from loguru import logger


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed `random`, `numpy`, and torch (CPU + CUDA).

    Args:
        seed: integer seed used for every RNG.
        deterministic: if True, also flip cuDNN and torch into deterministic
            mode at the cost of throughput. Off by default.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"seed={seed} deterministic={deterministic}")
