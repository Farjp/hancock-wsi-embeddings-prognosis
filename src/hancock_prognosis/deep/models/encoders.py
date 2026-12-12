"""Modality-specific MLP encoders.

Each encoder maps raw features to a fixed-size latent vector.
All encoders share the same ``MLPEncoder`` backbone but are
instantiated independently so they can be ablated.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


class MLPEncoder(nn.Module):
    """Generic MLP branch for tabular / embedding features.

    Architecture per layer: Linear → ReLU → Dropout.
    No batch normalization by default — with small cohorts (<1000 patients)
    batch statistics are unreliable and can hurt performance.

    Parameters
    ----------
    input_dim : number of input features.
    hidden_dim : width of hidden layers.
    output_dim : size of the latent vector produced.
    n_layers : number of hidden layers (≥ 1).
    dropout : dropout probability.
    use_batchnorm : add BatchNorm1d before activation (default False).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.3,
        use_batchnorm: bool = False,
    ) -> None:
        super().__init__()
        assert n_layers >= 1, "Need at least one hidden layer."

        layers: List[nn.Module] = []

        # First hidden layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout(dropout))

        # Additional hidden layers
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))

        # Projection to latent space
        layers.append(nn.Linear(hidden_dim, output_dim))
        layers.append(nn.ReLU(inplace=True))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map input features to a latent vector.

        Parameters
        ----------
        x : (batch, input_dim)

        Returns
        -------
        (batch, output_dim)
        """
        return self.net(x)


def build_clinicopathological_encoder(
    input_dim: int,
    hidden_dim: int = 128,
    output_dim: int = 64,
    n_layers: int = 2,
    dropout: float = 0.3,
) -> MLPEncoder:
    """Factory for the merged clinicopathological-feature encoder."""
    return MLPEncoder(input_dim, hidden_dim, output_dim, n_layers, dropout)


def build_wsi_encoder(
    input_dim: int,
    hidden_dim: int = 128,
    output_dim: int = 64,
    n_layers: int = 2,
    dropout: float = 0.3,
) -> MLPEncoder:
    """Factory for the WSI-embedding encoder."""
    return MLPEncoder(input_dim, hidden_dim, output_dim, n_layers, dropout)


class AttentionMILEncoder(nn.Module):
    """Gated attention MIL encoder for per-patch WSI embeddings.

    Reference: Ilse, Tomczak & Welling, ICML 2018, "Attention-based
    Deep Multiple Instance Learning". Architecture:

        per-patch MLP:   1024 → hidden_dim
        gated attention: a_i = tanh(V·h_i) ⊙ sigmoid(U·h_i)
                         e_i = w · a_i
                         α   = softmax(e)
        slide vector:    Σ_i α_i · h_i
        output proj:     hidden_dim → output_dim

    Deliberately small to "force WSI to prove value" before being added
    to a larger multimodal model.

    Parameters
    ----------
    input_dim : per-patch feature dim (1024 for UNI).
    hidden_dim : per-patch encoded dim and attention input dim.
    output_dim : latent dim emitted to fusion (matches other encoders).
    attn_dim : attention internal dim. Default hidden_dim // 2.
    dropout : dropout after the per-patch MLP.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        attn_dim: Optional[int] = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if attn_dim is None:
            attn_dim = max(hidden_dim // 2, 32)

        # Per-patch encoder
        self.patch_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        # Gated attention
        self.attn_v = nn.Linear(hidden_dim, attn_dim)
        self.attn_u = nn.Linear(hidden_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate K patches → one slide latent.

        Parameters
        ----------
        x : (B, K, input_dim) per-patch features.

        Returns
        -------
        (B, output_dim) slide-level latent.
        """
        if x.dim() != 3:
            raise ValueError(
                f"AttentionMILEncoder expects (B, K, D); got shape {tuple(x.shape)}"
            )
        h = self.patch_mlp(x)                                   # (B, K, hidden)
        a = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))  # (B, K, attn)
        e = self.attn_w(a).squeeze(-1)                          # (B, K)
        alpha = torch.softmax(e, dim=-1).unsqueeze(-1)          # (B, K, 1)
        slide = (alpha * h).sum(dim=1)                          # (B, hidden)
        return self.out_proj(slide)                             # (B, output_dim)
