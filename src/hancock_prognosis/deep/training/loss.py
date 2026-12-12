"""Censoring-aware survival loss functions.

Primary: discrete-time negative log-likelihood (NLL) for interval-censored
survival data.  This is the standard loss for Nnet-survival / DRSA / MultiSurv
style discrete-time models.

The module is designed so additional losses (Cox, ranking, RMST) can be
added as separate classes later.

References
----------
* Gensheimer & Narasimhan (2019) — "A scalable discrete-time survival model
  for neural networks."  PeerJ 7:e6257.
* Vale-Silva & Rohr (2021) — "Long-term cancer survival prediction using
  multimodal deep learning."  Sci Rep 11:13505.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DiscreteTimeSurvivalNLL(nn.Module):
    """Negative log-likelihood for discrete-time survival.

    For a patient in time bin k:
      - If event=1 (uncensored): the patient died in bin k.
        Likelihood = S(t_{k-1}) * h_k = [∏_{j<k} (1-h_j)] * h_k
      - If event=0 (censored): the patient survived past bin k.
        Likelihood = S(t_k) = ∏_{j≤k} (1-h_j)

    We compute the negative log-likelihood of these terms.

    Parameters
    ----------
    reduction : 'mean' (default) or 'sum'.
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        assert reduction in ("mean", "sum")
        self.reduction = reduction

    def forward(
        self,
        hazards: torch.Tensor,
        time_bin: torch.Tensor,
        event: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the loss.

        Parameters
        ----------
        hazards : (B, n_bins) — predicted conditional hazard probabilities ∈ (0,1).
        time_bin : (B,) — integer bin index for each patient (0-indexed).
        event : (B,) — 1 if the event occurred, 0 if censored.

        Returns
        -------
        Scalar loss tensor.
        """
        eps = 1e-7
        batch_size, n_bins = hazards.shape

        # Clamp for numerical stability
        hazards = hazards.clamp(eps, 1.0 - eps)

        # Build a mask: for each patient, bins 0..time_bin are "active"
        # Shape: (B, n_bins)
        bin_indices = torch.arange(n_bins, device=hazards.device).unsqueeze(0)  # (1, n_bins)
        time_bin_expanded = time_bin.unsqueeze(1)  # (B, 1)

        # Bins before the event/censor bin: patient survived these
        survived_mask = (bin_indices < time_bin_expanded).float()  # (B, n_bins)
        # The event/censor bin itself
        event_bin_mask = (bin_indices == time_bin_expanded).float()  # (B, n_bins)

        # Log-likelihood components
        # 1) Log-survival for bins before the event bin
        log_surv = survived_mask * torch.log(1.0 - hazards + eps)

        # 2) For the event bin:
        #    - uncensored: log(h_k)
        #    - censored: log(1 - h_k)
        event_float = event.float().unsqueeze(1)  # (B, 1)
        log_event_bin = event_bin_mask * (
            event_float * torch.log(hazards + eps)
            + (1.0 - event_float) * torch.log(1.0 - hazards + eps)
        )

        # Total log-likelihood per patient
        log_lik = (log_surv + log_event_bin).sum(dim=1)  # (B,)

        # Negative log-likelihood
        nll = -log_lik

        if self.reduction == "mean":
            return nll.mean()
        return nll.sum()
