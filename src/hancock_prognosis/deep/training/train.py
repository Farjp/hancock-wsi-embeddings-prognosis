"""Training loop of the deep survival models (Notes S4 to S6).

Features:
    * Early stopping on validation loss.
    * Checkpoint saving (best model by val loss).
    * Per-epoch logging of loss + survival metrics.
    * Clean device handling.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from ..models.hancock_surv import HANCOCKSurv
from ..models.survival_head import SurvivalHead
from .loss import DiscreteTimeSurvivalNLL
from hancock_prognosis.survival_metrics import evaluate_survival

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move tensor values in a batch dict to the given device."""
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def _collect_predictions(
    model: HANCOCKSurv,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Run inference and collect predictions.

    Returns
        (events, durations, time_bins, hazards, survival)
    where ``hazards`` and ``survival`` are ``(N, n_bins)``.
    """
    model.eval()
    all_events, all_durations, all_time_bins = [], [], []
    all_out1, all_out2 = [], []
    has_out2 = True

    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            o1, o2 = model(batch)

            all_events.append(batch["event"].cpu().numpy())
            all_durations.append(batch["duration"].cpu().numpy())
            all_time_bins.append(batch["time_bin"].cpu().numpy())
            all_out1.append(o1.cpu().numpy())
            if o2 is None:
                has_out2 = False
            else:
                all_out2.append(o2.cpu().numpy())

    out2 = np.concatenate(all_out2) if has_out2 and all_out2 else None
    return (
        np.concatenate(all_events),
        np.concatenate(all_durations),
        np.concatenate(all_time_bins),
        np.concatenate(all_out1),
        out2,
    )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Training manager for HANCOCKSurv.

    Parameters
    ----------
    model : the survival model.
    train_loader, val_loader : DataLoaders.
    lr : learning rate.
    weight_decay : L2 regularisation.
    max_epochs : maximum training epochs.
    patience : early-stopping patience (epochs without val improvement).
    device : torch device.
    checkpoint_dir : where to save the best model.
    bin_edges : time bin edges for metric computation.
    """

    def __init__(
        self,
        model: HANCOCKSurv,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 200,
        patience: int = 20,
        device: torch.device = torch.device("cpu"),
        checkpoint_dir: str = "./results/checkpoints",
        bin_edges: Optional[np.ndarray] = None,
        loss: str = "discrete_nll",
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.max_epochs = max_epochs
        self.patience = patience
        self.bin_edges = bin_edges
        self.loss = loss

        if loss == "discrete_nll":
            self.criterion = DiscreteTimeSurvivalNLL(reduction="mean")
        else:
            raise ValueError(f"loss must be 'discrete_nll', got {loss!r}")
        self.optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        self.ckpt_dir = Path(checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Tracking
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [],
            "val_c_index": [], "val_ibs": [],
        }
        self.best_val_loss = float("inf")
        self.epochs_no_improve = 0
        self.best_epoch = 0

    def _train_one_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in self.train_loader:
            batch = _to_device(batch, self.device)
            o1, _ = self.model(batch)
            loss = self.criterion(o1, batch["time_bin"], batch["event"])

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def _validate(self) -> Tuple[float, Dict[str, float]]:
        events, durations, time_bins, out1, out2 = _collect_predictions(
            self.model, self.val_loader, self.device,
        )

        hazards, survival = out1, out2
        h_t = torch.from_numpy(hazards).to(self.device)
        tb_t = torch.from_numpy(time_bins).long().to(self.device)
        ev_t = torch.from_numpy(events).long().to(self.device)
        val_loss = self.criterion(h_t, tb_t, ev_t).item()

        metrics = {}
        if self.bin_edges is not None:
            metrics = evaluate_survival(events, durations, hazards, survival, self.bin_edges)
        return val_loss, metrics

    def fit(self) -> Dict[str, List[float]]:
        """Run training with early stopping.

        Returns
        -------
        Training history dict.
        """
        logger.info("Starting training — max %d epochs, patience %d", self.max_epochs, self.patience)
        t0 = time.time()

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self._train_one_epoch()
            val_loss, val_metrics = self._validate()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_c_index"].append(val_metrics.get("c_index", float("nan")))
            self.history["val_ibs"].append(val_metrics.get("ibs", float("nan")))

            c_idx = val_metrics.get("c_index", float("nan"))
            ibs = val_metrics.get("ibs", float("nan"))

            logger.info(
                "Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f  "
                "C-idx=%.4f  IBS=%.4f",
                epoch, self.max_epochs, train_loss, val_loss, c_idx, ibs,
            )

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_no_improve = 0
                self.best_epoch = epoch
                self._save_checkpoint("best_model.pt")
            else:
                self.epochs_no_improve += 1

            if self.epochs_no_improve >= self.patience:
                logger.info(
                    "Early stopping at epoch %d (no improvement for %d epochs).",
                    epoch, self.patience,
                )
                break

        elapsed = time.time() - t0
        logger.info(
            "Training complete in %.1f s — best epoch %d (val_loss=%.4f).",
            elapsed, self.best_epoch, self.best_val_loss,
        )
        return self.history

    def _save_checkpoint(self, filename: str) -> None:
        path = self.ckpt_dir / filename
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": self.best_epoch,
            "val_loss": self.best_val_loss,
        }, path)
        logger.debug("Saved checkpoint: %s", path)

    def load_best(self) -> None:
        """Load the best checkpoint back into the model."""
        path = self.ckpt_dir / "best_model.pt"
        if path.exists():
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            logger.info("Loaded best model from epoch %d.", ckpt.get("epoch", "?"))
        else:
            logger.warning("No checkpoint found at %s", path)
