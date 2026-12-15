"""Test-set evaluation of the deep survival models (Notes S4 to S6).

Loads the best checkpoint and computes all survival metrics on the
held-out test set.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..models.hancock_surv import HANCOCKSurv
from .train import _collect_predictions, _to_device
from hancock_prognosis.survival_metrics import evaluate_survival

logger = logging.getLogger(__name__)


def evaluate_model(
    model: HANCOCKSurv,
    test_loader: DataLoader,
    device: torch.device,
    bin_edges: np.ndarray,
) -> Dict[str, float]:
    """Evaluate a trained model on the test set.

    Parameters
    ----------
    model : trained HANCOCKSurv (weights already loaded).
    test_loader : test DataLoader.
    device : torch device.
    bin_edges : time bin edges.

    Returns
    -------
    Dict of metric_name → value.
    """
    events, durations, time_bins, out1, out2 = _collect_predictions(
        model, test_loader, device,
    )

    hazards, survival = out1, out2
    metrics = evaluate_survival(events, durations, hazards, survival, bin_edges)

    logger.info("=" * 50)
    logger.info("  TEST SET RESULTS")
    logger.info("=" * 50)
    for k, v in metrics.items():
        logger.info("  %20s: %.4f", k, v)
    logger.info("=" * 50)

    return metrics
