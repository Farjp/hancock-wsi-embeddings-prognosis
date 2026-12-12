"""Survival prediction head for discrete-time models.

Outputs conditional hazard probabilities for each time bin.
The predicted survival function is obtained by taking the cumulative
product of (1 - hazard) across bins.

Design follows the MultiSurv/Nnet-survival/DRSA convention:
    P(T > t_k | T > t_{k-1}) = 1 - h_k
    S(t_k) = ∏_{j=1}^{k} (1 - h_j)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SurvivalHead(nn.Module):
    """Discrete-time survival head.

    Parameters
    ----------
    input_dim : size of the fused representation.
    hidden_dim : hidden-layer width.
    n_time_bins : number of discrete time intervals.
    n_layers : number of FC layers before the output.
    dropout : dropout probability.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        n_time_bins: int = 20,
        n_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        layers = []
        in_dim = input_dim
        for _ in range(n_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim

        self.fc = nn.Sequential(*layers)
        self.hazard_layer = nn.Linear(hidden_dim, n_time_bins)
        self.n_time_bins = n_time_bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict conditional hazard probabilities.

        Parameters
        ----------
        x : (batch, input_dim) — fused representation.

        Returns
        -------
        hazards : (batch, n_time_bins) — values in (0, 1) via sigmoid.
        """
        x = self.fc(x)
        hazards = torch.sigmoid(self.hazard_layer(x))
        return hazards

    @staticmethod
    def hazards_to_survival(hazards: torch.Tensor) -> torch.Tensor:
        """Convert conditional hazards to survival probabilities.

        S(t_k) = ∏_{j=1}^{k} (1 - h_j)

        Parameters
        ----------
        hazards : (batch, n_time_bins) in (0, 1).

        Returns
        -------
        survival : (batch, n_time_bins) — cumulative survival.
        """
        return torch.cumprod(1.0 - hazards, dim=-1)
