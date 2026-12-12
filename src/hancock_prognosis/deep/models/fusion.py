"""Fusion strategies for combining modality latent vectors.

`ConcatFusion` is the legacy concatenation-based early fusion.
`MaskedFusion` is a gated sum-fusion that respects per-modality
availability masks — needed when training on patients with
incomplete modality coverage.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    """Concatenate modality latent vectors along the feature dimension.

    Optionally applies a learned projection after concatenation to reduce
    the fused dimension.

    Parameters
    ----------
    input_dims : list of latent-vector sizes (one per modality).
    project_dim : if > 0, project the concatenated vector to this size.
    dropout : dropout after the optional projection.
    """

    def __init__(
        self,
        input_dims: List[int],
        project_dim: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.total_dim = sum(input_dims)
        self.project_dim = project_dim

        if project_dim > 0:
            self.projection = nn.Sequential(
                nn.Linear(self.total_dim, project_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
            self.output_dim = project_dim
        else:
            self.projection = None
            self.output_dim = self.total_dim

    def forward(
        self,
        latents: List[torch.Tensor],
        masks: Optional[List[torch.Tensor]] = None,  # accepted for API parity, ignored
    ) -> torch.Tensor:
        """Fuse a list of (batch, d_i) tensors → (batch, output_dim).

        Parameters
        ----------
        latents : list of tensors, one per modality.
        masks : ignored. Accepted so the model can call fusion identically
                regardless of which fusion strategy is configured.

        Returns
        -------
        Fused tensor of shape (batch, output_dim).
        """
        x = torch.cat(latents, dim=-1)
        if self.projection is not None:
            x = self.projection(x)
        return x


class MaskedFusion(nn.Module):
    """Gated sum-fusion that respects per-modality availability masks.

    For each present modality i:
        g_i = sigmoid(W_i · h_i)        # per-modality gate
        h_i' = m_i · g_i · h_i           # masked, gated latent
    Final fused vector:
        h = sum_i h_i'  /  (sum_i m_i + eps)

    This averages over present modalities only, so missing modalities
    contribute zero (rather than appearing as the standardized "average
    patient" with a zero-fill, which is the failure mode of
    naïve-concat-with-zero-fill).

    Requires all latent dims to be equal (sum-fusion constraint).
    Use ConcatFusion for heterogeneous latent dims.

    Possible extension: replace zero-filled missing input
    embeddings with a learnable per-modality parameter at the encoder
    boundary. The fusion math here is unchanged in that case — masks
    still gate the contribution.
    """

    def __init__(
        self,
        input_dims: List[int],
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not input_dims:
            raise ValueError("MaskedFusion needs at least one input dim.")
        if any(d != input_dims[0] for d in input_dims):
            raise ValueError(
                f"MaskedFusion requires all latent dims equal; got {input_dims}. "
                "Either match encoder_output across modalities or use ConcatFusion."
            )
        self.latent_dim = input_dims[0]
        self.n_modalities = len(input_dims)
        self.gates = nn.ModuleList(
            [nn.Linear(d, d) for d in input_dims]
        )
        self.eps = eps
        self.output_dim = self.latent_dim

    def forward(
        self,
        latents: List[torch.Tensor],
        masks: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Fuse a list of (B, d) tensors → (B, d) using availability masks.

        Parameters
        ----------
        latents : list of (B, d) tensors. All d must match.
        masks : list of (B,) tensors, 0/1 availability per modality.
                If None, all modalities are assumed present (mask=1).

        Returns
        -------
        Fused tensor (B, d).
        """
        if len(latents) != self.n_modalities:
            raise ValueError(
                f"Expected {self.n_modalities} latents, got {len(latents)}"
            )
        if masks is None:
            masks = [torch.ones(latents[0].shape[0], device=latents[0].device)
                     for _ in latents]
        if len(masks) != self.n_modalities:
            raise ValueError(
                f"Expected {self.n_modalities} masks, got {len(masks)}"
            )

        weighted = torch.zeros_like(latents[0])
        denom = torch.zeros(latents[0].shape[0], 1, device=latents[0].device)

        for h, m, gate in zip(latents, masks, self.gates):
            m_b = m.float().unsqueeze(-1)            # (B, 1)
            g = torch.sigmoid(gate(h))               # (B, d)
            weighted = weighted + m_b * g * h
            denom = denom + m_b

        return weighted / (denom + self.eps)
