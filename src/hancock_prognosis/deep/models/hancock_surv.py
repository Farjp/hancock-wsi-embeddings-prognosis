"""HANCOCKSurv — multimodal early-fusion survival model.

Inspired by MultiSurv (Vale-Silva & Rohr, 2021) but adapted to HANCOCK's
three modalities (clinicopathological, WSI LymphNode, WSI PrimaryTumor)
and designed as a strong baseline for the survival benchmark.

Architecture:
    clinicopathological ──► MLPEncoder ──┐
    wsi_lymphnode       ──► MLPEncoder ──├──► ConcatFusion ──► SurvivalHead ──► hazards
    wsi_primary_tumor   ──► MLPEncoder ──┘
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .encoders import MLPEncoder, AttentionMILEncoder
from .fusion import ConcatFusion, MaskedFusion
from .survival_head import SurvivalHead

# Canonical ordering of modalities (must match batch dict keys).
MODALITY_NAMES = ["clinicopathological", "wsi_lymphnode", "wsi_primary_tumor"]


def _mask_key(modality: str) -> str:
    return f"mask_{modality}"


class HANCOCKSurv(nn.Module):
    """Multimodal early-fusion survival model for HANCOCK.

    Parameters
    ----------
    clinicopathological_dim : input dimensionality for the merged
        clinical+pathological tabular features.
    wsi_lymphnode_dim : input dimensionality for WSI LymphNode embeddings.
    wsi_primary_tumor_dim : input dimensionality for WSI PrimaryTumor embeddings.
    encoder_hidden : hidden size for all encoders.
    encoder_output : latent vector size per encoder.
    encoder_layers : number of hidden layers per encoder.
    encoder_dropout : dropout for encoders.
    fusion_hidden : hidden size for the survival head FC block.
    fusion_layers : number of FC layers in survival head.
    fusion_dropout : dropout for fusion / survival head.
    n_time_bins : number of discrete survival time intervals.
    """

    def __init__(
        self,
        clinicopathological_dim: int,
        wsi_lymphnode_dim: int,
        wsi_primary_tumor_dim: int,
        encoder_hidden: int = 128,
        encoder_output: int = 64,
        encoder_layers: int = 2,
        encoder_dropout: float = 0.3,
        fusion_hidden: int = 128,
        fusion_layers: int = 2,
        fusion_dropout: float = 0.3,
        n_time_bins: int = 20,
        fusion_type: str = "concat",
        wsi_aggregation: str = "mean",
        loss: str = "discrete_nll",
    ) -> None:
        super().__init__()

        self.modality_dims = {
            "clinicopathological": clinicopathological_dim,
            "wsi_lymphnode": wsi_lymphnode_dim,
            "wsi_primary_tumor": wsi_primary_tumor_dim,
        }

        # --- Modality encoders ---
        self.encoders = nn.ModuleDict()
        self.active_modalities: List[str] = []
        active_dims: List[int] = []

        is_wsi = lambda n: n.startswith("wsi_")
        for name in MODALITY_NAMES:
            dim = self.modality_dims[name]
            if dim > 0:
                if is_wsi(name) and wsi_aggregation == "attention_mil":
                    self.encoders[name] = AttentionMILEncoder(
                        input_dim=dim,
                        hidden_dim=encoder_hidden,
                        output_dim=encoder_output,
                        dropout=encoder_dropout,
                    )
                    active_dims.append(encoder_output)
                elif encoder_layers == 0:
                    # Identity passthrough: the raw input features go straight
                    # to fusion (early fusion, no per-modality encoder).
                    self.encoders[name] = nn.Identity()
                    active_dims.append(dim)
                else:
                    self.encoders[name] = MLPEncoder(
                        dim, encoder_hidden, encoder_output,
                        encoder_layers, encoder_dropout,
                    )
                    active_dims.append(encoder_output)
                self.active_modalities.append(name)

        if not active_dims:
            raise ValueError("At least one modality must have dim > 0.")

        # --- Fusion ---
        if fusion_type == "concat":
            self.fusion = ConcatFusion(active_dims)
        elif fusion_type == "masked":
            self.fusion = MaskedFusion(active_dims)
        else:
            raise ValueError(
                f"fusion_type must be 'concat' or 'masked', got {fusion_type!r}"
            )
        self.fusion_type = fusion_type

        # --- Survival / risk head ---
        if loss == "discrete_nll":
            self.survival_head = SurvivalHead(
                input_dim=self.fusion.output_dim,
                hidden_dim=fusion_hidden,
                n_time_bins=n_time_bins,
                n_layers=fusion_layers,
                dropout=fusion_dropout,
            )
        else:
            raise ValueError(
                f"loss must be 'discrete_nll', got {loss!r}"
            )

        self.loss = loss
        self.n_time_bins = n_time_bins

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass.

        Parameters
        ----------
        batch : dict with keys from MODALITY_NAMES (each a (B, D) tensor).
            Optionally also ``mask_<modality>`` keys (each a (B,) 0/1
            tensor) — required when ``fusion_type='masked'``, ignored
            otherwise. Missing mask keys default to all-ones.

        Returns
        -------
        (hazards, survival) — both ``(B, n_time_bins)``.
        """
        latents: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        ref_tensor = None
        for name in self.active_modalities:
            x = batch[name]
            latents.append(self.encoders[name](x))
            ref_tensor = x
            mk = batch.get(_mask_key(name))
            if mk is None:
                mk = torch.ones(x.shape[0], device=x.device)
            masks.append(mk)

        fused = self.fusion(latents, masks)
        out = self.survival_head(fused)

        survival = SurvivalHead.hazards_to_survival(out)
        return out, survival

    @classmethod
    def from_config(cls, cfg) -> "HANCOCKSurv":
        """Instantiate from a ModelConfig dataclass."""
        return cls(
            clinicopathological_dim=cfg.clinicopathological_input_dim,
            wsi_lymphnode_dim=cfg.wsi_lymphnode_dim,
            wsi_primary_tumor_dim=cfg.wsi_primary_tumor_dim,
            encoder_hidden=cfg.encoder_hidden_dim,
            encoder_output=cfg.encoder_output_dim,
            encoder_layers=cfg.encoder_n_layers,
            encoder_dropout=cfg.encoder_dropout,
            fusion_hidden=cfg.fusion_hidden_dim,
            fusion_layers=cfg.fusion_n_layers,
            fusion_dropout=cfg.fusion_dropout,
            n_time_bins=cfg.n_time_bins,
            fusion_type=getattr(cfg, "fusion_type", "concat"),
            wsi_aggregation=getattr(cfg, "wsi_aggregation", "mean"),
            loss=getattr(cfg, "loss", "discrete_nll"),
        )
