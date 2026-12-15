"""Configuration of the data paths, the endpoints and the deep survival models.

All hyperparameters and paths live here as dataclasses so they are
inspectable, serializable, and never scattered across notebooks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# Path configuration
# ---------------------------------------------------------------------------

@dataclass
class PathConfig:
    """Paths to every data source, relative to the repository root.

    The HANCOCK download goes under data/ (see data/README.md):
        data/
        ├── StructuredData/            clinical_data.json, pathological_data.json, blood_data.json
        ├── DataSplits_DataDictionaries/dataset_split_in.json
        ├── WSI_UNI/WSI_UNI_encodings/ WSI_LymphNode/h5_files/, WSI_PrimaryTumor/
        └── TMA/tma_cell_density.csv   (deep models of Notes S4 to S6 only)
    """
    clinical_json: str = "data/StructuredData/clinical_data.json"
    pathological_json: str = "data/StructuredData/pathological_data.json"
    split_file: str = "data/DataSplits_DataDictionaries/dataset_split_in.json"
    wsi_lymphnode_dir: str = "data/WSI_UNI/WSI_UNI_encodings/WSI_LymphNode/h5_files"
    wsi_primary_tumor_dir: str = "data/WSI_UNI/WSI_UNI_encodings/WSI_PrimaryTumor"
    tma_cell_density_csv: str = "data/TMA/tma_cell_density.csv"
    output_dir: str = "results"


# ---------------------------------------------------------------------------
# Model / training configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Architecture and training hyperparameters."""

    # --- Encoder dimensions (set dynamically after preprocessing) ---
    clinicopathological_input_dim: int = 0
    wsi_lymphnode_dim: int = 0
    wsi_primary_tumor_dim: int = 0

    encoder_hidden_dim: int = 128
    encoder_output_dim: int = 64         # latent vector per branch
    encoder_n_layers: int = 2
    encoder_dropout: float = 0.5

    # --- Fusion / survival head ---
    fusion_hidden_dim: int = 128
    fusion_n_layers: int = 2
    fusion_dropout: float = 0.5
    n_time_bins: int = 20                # discrete time intervals

    # --- Training ---
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    max_epochs: int = 200
    patience: int = 20                   # early-stopping patience
    seed: int = 42

    # --- Device ---
    device: str = "auto"                 # "auto", "cpu", "cuda", "cuda:0", ...

    # --- Validation split ---
    val_fraction: float = 0.15
    val_split_seed: int = 42             # deterministic val carve-out

    # --- Feature-set ablation ---
    # If True: drop adjuvant-therapy columns so the tabular feature set is
    # limited to information available at time of diagnosis / initial
    # pathology. Post-baseline follow-up columns (days_to_last_information,
    # days_to_recurrence, progress_*, metastasis_*) are always excluded.
    strict_baseline: bool = False

    # If True: append TMA cell-density measurements (CD3 / CD8 in tumor
    # center and invasion front) as extra numeric columns on the
    # clinicopathological feature frame. Source CSV path is in PathConfig.
    use_tma_cell_density: bool = True

    # If True: restrict the clinicopathological feature frame to ONLY the
    # TMA cell-density columns (drops all clinical+pathological columns
    # except the 4 CD3/CD8 densities). Implies use_tma_cell_density=True.
    # Used for the tissue-microarray-only deep model of Note S5.
    tma_only: bool = False

    # How to handle "deceased not tumor specific" patients in the
    # cancer-specific survival target (target_kind "os"). The paper uses "censor".
    #   "censor": flip event to 0, keep duration (treats non-cancer death as
    #             a competing-risk censoring time — biostatistical default).
    #   "drop":   remove these patients from training/eval entirely.
    #   "keep":   leave event=1 (legacy behavior; mixes causes of death).
    # Patients with unknown cause ("deceased" without specificity) are
    # always treated as events. Ignored when target_kind != "os".
    competing_risk: str = "censor"

    # Survival endpoint:
    #   "os":  cancer-specific survival from diagnosis (not overall survival,
    #          despite the name): with competing_risk "censor", death from the
    #          cancer is the event, other deaths are censored, and deaths
    #          without a recorded cause count as events.
    #   "rfs_disease": time to recurrence from first treatment, event = first
    #          of {recurrence, metastasis_1, progress_1}; deaths are censored.
    #   "rfs": recurrence-free survival from first treatment, event = first of
    #          {recurrence, metastasis_1, progress_1, death}; the paper uses it
    #          only for the count of its events in Note S15.
    #   For "rfs_disease" and "rfs", patients without `days_to_first_treatment`
    #   and patients with negative event-time-from-treatment are dropped.
    target_kind: str = "os"

    # --- Missing-modality handling ---
    # If True (default): patients missing any modality are dropped before
    # training. If False: all patients with valid targets are kept; missing
    # modality vectors are zero-filled and a per-modality 0/1 mask is
    # emitted by the dataset. Mask-aware fusion (`fusion_type="masked"`)
    # is needed to use this signal correctly.
    complete_case: bool = True

    # Modality on/off switches. When False, the corresponding loader is
    # skipped in `build_feature_store` and the model's encoder for that
    # modality is not instantiated (dim=0). Used for clinical-only
    # ablation: set both to False.
    use_wsi_lymphnode: bool = True
    use_wsi_primary_tumor: bool = True
    # If False, skip clinicopath feature loading (target extraction still
    # uses the clinical JSON). Used for WSI-only ablation.
    use_clinicopath: bool = True

    # Fusion strategy: "concat" (legacy, dimension-summing concatenation)
    # or "masked" (gated sum-fusion that respects per-modality masks).
    # MaskedFusion requires all encoders to share the same output dim.
    fusion_type: str = "concat"

    # WSI aggregation strategy:
    #   "mean":          mean-pool patch embeddings to one (1024,) vector
    #                    per patient at load time (legacy default).
    #   "attention_mil": keep per-patch features; sample K patches per
    #                    __getitem__ and apply gated attention MIL inside
    #                    the WSI encoder. K is fixed at 256.
    wsi_aggregation: str = "mean"

    # Loss: "discrete_nll", a discrete-time hazard head trained with the
    # negative log-likelihood (Gensheimer & Narasimhan), the only option the
    # deep models of Notes S4 to S6 use.
    loss: str = "discrete_nll"

    def to_json(self, path: str) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        return cls(**json.loads(Path(path).read_text()))


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""
    paths: PathConfig = field(default_factory=PathConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    experiment_name: str = "hancock_earlyfusion_v1"

    def to_json(self, path: str) -> None:
        Path(path).write_text(json.dumps({
            "paths": asdict(self.paths),
            "model": asdict(self.model),
            "experiment_name": self.experiment_name,
        }, indent=2))

    @classmethod
    def from_json(cls, path: str) -> "ExperimentConfig":
        """Load a full experiment config from JSON.

        The JSON may contain any subset of fields; missing fields keep
        their default values.
        """
        raw = json.loads(Path(path).read_text())
        paths = PathConfig(**raw["paths"]) if "paths" in raw else PathConfig()
        model = ModelConfig(**raw["model"]) if "model" in raw else ModelConfig()
        name = raw.get("experiment_name", "hancock_earlyfusion_v1")
        return cls(paths=paths, model=model, experiment_name=name)

    @classmethod
    def from_config_json(cls, path: str) -> "ExperimentConfig":
        """Load from a config.json that may only contain a 'paths' section.

        This is the primary entry point for the config.json file that
        users edit to specify data locations.
        """
        raw = json.loads(Path(path).read_text())
        paths = PathConfig(**raw["paths"]) if "paths" in raw else PathConfig()
        model = ModelConfig(**raw["model"]) if "model" in raw else ModelConfig()
        name = raw.get("experiment_name", "hancock_earlyfusion_v1")
        return cls(paths=paths, model=model, experiment_name=name)
