from __future__ import annotations

import random

import numpy as np
import torch
from utils.seed import set_seed


def test_set_seed_reproduces_torch_numpy_random() -> None:
    set_seed(42)
    a_torch = torch.randn(8)
    a_numpy = np.random.rand(8)
    a_random = [random.random() for _ in range(8)]

    set_seed(42)
    b_torch = torch.randn(8)
    b_numpy = np.random.rand(8)
    b_random = [random.random() for _ in range(8)]

    assert torch.equal(a_torch, b_torch)
    assert (a_numpy == b_numpy).all()
    assert a_random == b_random


def test_set_seed_deterministic_flag_toggles_backend() -> None:
    set_seed(7, deterministic=True)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    set_seed(7, deterministic=False)
