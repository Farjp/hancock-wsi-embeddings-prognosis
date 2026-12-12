"""Reproducibility utilities."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seeds for full reproducibility.

    Covers: Python stdlib, NumPy, PyTorch (CPU + CUDA).
    """
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(preference: str = "auto"):
    """Resolve device string to a torch.device.

    Parameters
    ----------
    preference : "auto", "cpu", "cuda", or "cuda:N".

    Returns
    -------
    torch.device
    """
    import torch

    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(preference)
