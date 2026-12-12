"""PyTorch Dataset for HANCOCK multimodal survival prediction.

Returns tensors in a consistent dictionary format:
    {
        "clinicopathological": Tensor,
        "wsi_lymphnode": Tensor,
        "wsi_primary_tumor": Tensor,
        "event": Tensor,        # 0/1
        "duration": Tensor,     # continuous months
        "time_bin": Tensor,     # discrete bin index
        "patient_id": str,
    }
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from hancock_prognosis.data.preprocessing import FeatureStore
from .feature_alignment import filter_ids_to_complete

logger = logging.getLogger(__name__)


# Patches sampled per WSI per __getitem__ when wsi_aggregation == "attention_mil".
# Same value at train and eval time for code-path simplicity (Ilse 2018-style MIL).
N_PATCHES_SAMPLED = 256


class HANCOCKSurvivalDataset(Dataset):
    """Multimodal survival dataset for HANCOCK.

    Parameters
    ----------
    store : FeatureStore with preprocessed feature matrices.
    patient_ids : explicit list of patient IDs for this split.
    complete_case : if True, keep only patients with all modalities.
    """

    def __init__(
        self,
        store: FeatureStore,
        patient_ids: List[str],
        complete_case: bool = True,
    ) -> None:
        super().__init__()

        if complete_case:
            self.patient_ids = filter_ids_to_complete(patient_ids, store)
        else:
            # Keep patients that have a valid target AND at least one active
            # modality. "Active" = modality is loaded into the store (either as
            # mean-pool DataFrame or as a path index for attention-MIL).
            target_ids = set(store.targets.index) if store.targets is not None else set()

            cp_ids = (
                set(store.clinicopathological_features.index)
                if store.clinicopathological_features is not None else set()
            )
            ln_ids: set = set()
            if store.wsi_lymphnode is not None:
                ln_ids = set(store.wsi_lymphnode.index)
            elif store.wsi_lymphnode_paths is not None:
                ln_ids = set(store.wsi_lymphnode_paths.keys())
            pt_ids: set = set()
            if store.wsi_primary_tumor is not None:
                pt_ids = set(store.wsi_primary_tumor.index)
            elif store.wsi_primary_tumor_paths is not None:
                pt_ids = set(store.wsi_primary_tumor_paths.keys())
            any_modality = cp_ids | ln_ids | pt_ids

            kept = [pid for pid in patient_ids if pid in target_ids and pid in any_modality]
            dropped = [pid for pid in patient_ids if pid in target_ids and pid not in any_modality]
            if dropped:
                logger.info(
                    "complete_case=False: dropped %d patients with valid targets but "
                    "zero active modalities.",
                    len(dropped),
                )
            self.patient_ids = kept

        if len(self.patient_ids) == 0:
            raise RuntimeError(
                "No patients remaining after alignment. Check data paths and "
                "modality availability."
            )

        self.store = store

        # Pre-convert to numpy for speed (mean-pool mode)
        self._clinicopathological = self._to_numpy(store.clinicopathological_features)
        self._wsi_lymphnode = self._to_numpy(store.wsi_lymphnode)
        self._wsi_primary_tumor = self._to_numpy(store.wsi_primary_tumor)

        # attention-MIL mode: paths instead of pre-loaded vectors
        self._wsi_lymphnode_paths = store.wsi_lymphnode_paths
        self._wsi_primary_tumor_paths = store.wsi_primary_tumor_paths

        # Dimensions for model config
        self.clinicopathological_dim = store.n_clinicopathological
        self.wsi_lymphnode_dim = store.n_wsi_lymphnode
        self.wsi_primary_tumor_dim = store.n_wsi_primary_tumor

        def _ln_present(p: str) -> bool:
            return (
                (self._wsi_lymphnode is not None and p in self._wsi_lymphnode)
                or (self._wsi_lymphnode_paths is not None and p in self._wsi_lymphnode_paths)
            )

        def _pt_present(p: str) -> bool:
            return (
                (self._wsi_primary_tumor is not None and p in self._wsi_primary_tumor)
                or (self._wsi_primary_tumor_paths is not None and p in self._wsi_primary_tumor_paths)
            )

        self._ln_present = _ln_present
        self._pt_present = _pt_present

        # Per-modality coverage on this dataset's patient subset
        cp_cov = sum(
            1 for p in self.patient_ids
            if self._clinicopathological is not None and p in self._clinicopathological
        )
        ln_cov = sum(1 for p in self.patient_ids if _ln_present(p))
        pt_cov = sum(1 for p in self.patient_ids if _pt_present(p))
        n = len(self.patient_ids)
        # Distribution of modalities-per-patient (relevant when complete_case=False)
        per_patient_count: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        for p in self.patient_ids:
            k = (
                int(self._clinicopathological is not None and p in self._clinicopathological)
                + int(_ln_present(p))
                + int(_pt_present(p))
            )
            per_patient_count[k] = per_patient_count.get(k, 0) + 1
        avg_mods = (
            sum(k * v for k, v in per_patient_count.items()) / max(n, 1)
        )
        logger.info(
            "Dataset: %d patients | clinicopath=%d (%d/%d), wsi_ln=%d (%d/%d), "
            "wsi_pt=%d (%d/%d) | avg modalities/patient=%.2f, "
            "n_modalities histogram: %s",
            n,
            self.clinicopathological_dim, cp_cov, n,
            self.wsi_lymphnode_dim, ln_cov, n,
            self.wsi_primary_tumor_dim, pt_cov, n,
            avg_mods,
            {k: v for k, v in per_patient_count.items() if v > 0},
        )

    @staticmethod
    def _to_numpy(df: Optional[Any]) -> Optional[Dict[str, np.ndarray]]:
        """Convert a DataFrame to a dict of {patient_id: ndarray}."""
        if df is None:
            return None
        out = {}
        for pid in df.index:
            out[str(pid)] = df.loc[pid].values.astype(np.float32)
        return out

    @staticmethod
    def _wsi_tensor(
        pid: str,
        mean_dict: Optional[Dict[str, np.ndarray]],
        paths_dict: Optional[Dict[str, Any]],
        dim: int,
        present: bool,
    ) -> torch.Tensor:
        """Return WSI tensor for one patient.

        - mean-pool mode: (D,) — pre-loaded standardized vector.
        - attention-MIL mode: (K, D) — K random patches sampled from the h5
          file (with replacement when n_patches < K).
        - missing: zero tensor of the appropriate shape (mean-pool returns
          (D,), attention-MIL returns (K, D) so the model branch sees the
          same shape regardless of presence).
        """
        if paths_dict is not None:
            if present:
                import h5py
                with h5py.File(paths_dict[pid], "r") as f:
                    feats = f["features"][:]  # (n_patches, D)
                n = feats.shape[0]
                if n >= N_PATCHES_SAMPLED:
                    idx = np.random.choice(n, size=N_PATCHES_SAMPLED, replace=False)
                else:
                    idx = np.random.choice(n, size=N_PATCHES_SAMPLED, replace=True)
                return torch.from_numpy(feats[idx].astype(np.float32))
            return torch.zeros(N_PATCHES_SAMPLED, dim, dtype=torch.float32)
        # Mean-pool mode (or modality disabled, dim=0)
        if mean_dict is not None and present:
            return torch.from_numpy(mean_dict[pid])
        return torch.zeros(dim, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pid = self.patient_ids[idx]

        sample: Dict[str, Any] = {"patient_id": pid}

        # --- Features (with availability masks) ---
        # For each modality: emit a (D,) tensor and a scalar mask (1=present,
        # 0=missing). Missing modalities are zero-filled; mask-aware fusion
        # uses the mask to ignore them. Naive concat fusion ignores the mask
        # and treats zeros as "average patient" — accept the noise in that
        # mode for backward compatibility.
        clinic_present = (
            self._clinicopathological is not None
            and pid in self._clinicopathological
        )
        if clinic_present:
            sample["clinicopathological"] = torch.from_numpy(self._clinicopathological[pid])
        else:
            sample["clinicopathological"] = torch.zeros(
                self.clinicopathological_dim, dtype=torch.float32
            )
        sample["mask_clinicopathological"] = torch.tensor(
            1 if clinic_present else 0, dtype=torch.float32
        )

        ln_present = self._ln_present(pid)
        sample["wsi_lymphnode"] = self._wsi_tensor(
            pid, self._wsi_lymphnode, self._wsi_lymphnode_paths,
            self.wsi_lymphnode_dim, ln_present,
        )
        sample["mask_wsi_lymphnode"] = torch.tensor(
            1 if ln_present else 0, dtype=torch.float32
        )

        pt_present = self._pt_present(pid)
        sample["wsi_primary_tumor"] = self._wsi_tensor(
            pid, self._wsi_primary_tumor, self._wsi_primary_tumor_paths,
            self.wsi_primary_tumor_dim, pt_present,
        )
        sample["mask_wsi_primary_tumor"] = torch.tensor(
            1 if pt_present else 0, dtype=torch.float32
        )

        # --- Sanity: at least one modality must be present ---
        n_present = int(clinic_present) + int(ln_present) + int(pt_present)
        if n_present == 0:
            raise RuntimeError(
                f"Patient {pid} has zero modalities present. "
                "filter_ids_to_complete or build_feature_store should have "
                "excluded this case."
            )

        # --- Targets ---
        targets = self.store.targets
        if targets is not None and pid in targets.index:
            row = targets.loc[pid]
            sample["event"] = torch.tensor(int(row["event"]), dtype=torch.long)
            sample["duration"] = torch.tensor(float(row["duration"]), dtype=torch.float32)
            sample["time_bin"] = torch.tensor(int(row["time_bin"]), dtype=torch.long)
        else:
            sample["event"] = torch.tensor(0, dtype=torch.long)
            sample["duration"] = torch.tensor(0.0, dtype=torch.float32)
            sample["time_bin"] = torch.tensor(0, dtype=torch.long)

        return sample


def build_dataloaders(
    store: FeatureStore,
    train_ids: List[str],
    val_ids: List[str],
    test_ids: List[str],
    batch_size: int = 32,
    num_workers: int = 0,
    complete_case: bool = True,
) -> Dict[str, DataLoader]:
    """Build train / val / test DataLoaders.

    Returns dict with keys "train", "val", "test".
    """
    datasets = {}
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        ds = HANCOCKSurvivalDataset(store, ids, complete_case=complete_case)
        datasets[name] = ds

    loaders: Dict[str, DataLoader] = {}
    for name, ds in datasets.items():
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            drop_last=False,
        )
    return loaders
