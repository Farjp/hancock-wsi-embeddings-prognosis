"""Preprocessing — load raw HANCOCK data and prepare feature matrices.

Design principles
-----------------
* All normalization / encoding is **fit on training data only** and applied
  unchanged to val / test.
* Every feature set is documented inline.
* The module exposes ``FeatureStore`` which bundles per-patient feature
  vectors ready for the dataset class.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)

# ============================================================================
# Raw data loaders
# ============================================================================

def _load_json(path: Path) -> Dict[str, Any]:
    """Load a HANCOCK JSON file (patient-ID → record dict)."""
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    with open(path, "r") as f:
        return json.load(f)


def _json_to_dataframe(raw: Any) -> pd.DataFrame:
    """Convert a HANCOCK JSON payload to a DataFrame indexed by patient ID.

    Supports two formats:
    - List format (actual data): ``[{"patient_id": "001", ...}, ...]``
    - Dict format (legacy): ``{"001": {...}, ...}``
    """
    if isinstance(raw, list):
        df = pd.DataFrame(raw).set_index("patient_id")
    else:
        df = pd.DataFrame.from_dict(raw, orient="index")
        df.index.name = "patient_id"
    df.index = df.index.astype(str)
    return df


def load_clinical(path: Path) -> pd.DataFrame:
    """Load ``clinical_data.json`` → DataFrame indexed by patient ID."""
    return _json_to_dataframe(_load_json(path))


def load_pathological(path: Path) -> pd.DataFrame:
    """Load ``pathological_data.json`` → DataFrame indexed by patient ID."""
    return _json_to_dataframe(_load_json(path))


def load_clinicopathological(
    clinical_path: Path,
    pathological_path: Path,
) -> pd.DataFrame:
    """Merge clinical + pathological JSONs into one per-patient DataFrame.

    Both files cover the same 763 patients with no overlapping columns,
    so an inner join on ``patient_id`` is lossless. Domain-specific
    missing-value codes (``TX``/``NX`` for missing stage, the string
    ``hpv_association_p16`` substituted for grading in HPV-associated
    OPSCC cases) are already baked into the raw pathological data, so
    no extra recoding is performed here.
    """
    clin = load_clinical(clinical_path)
    path = load_pathological(pathological_path)

    overlap = set(clin.columns) & set(path.columns)
    if overlap:
        raise ValueError(
            f"Clinical and pathological data share columns: {overlap}. "
            "Merging them would be ambiguous — rename or drop before loading."
        )

    merged = clin.join(path, how="outer")
    logger.info(
        "Clinicopathological merge: %d patients (clinical=%d, pathological=%d) × %d cols",
        len(merged), len(clin), len(path), merged.shape[1],
    )
    return merged


# ============================================================================
# TMA cell-density loader
# ============================================================================

def load_tma_cell_density(path: Path) -> Optional[pd.DataFrame]:
    """Load TMA cell-density measurements (CD3 / CD8 in tumor center & invasion front).

    Returns
    -------
    DataFrame indexed by patient_id (str) with numeric columns
    (typically ``cd3_z``, ``cd3_inv``, ``cd8_z``, ``cd8_inv``), or ``None``
    if the file is missing.
    """
    path = Path(path)
    if not path.exists():
        logger.warning("TMA cell-density CSV not found: %s", path)
        return None
    df = pd.read_csv(path, dtype={"patient_id": str})
    df = df.set_index("patient_id")
    df.index = df.index.astype(str)
    logger.info("TMA cell-density: %d patients × %d cols", df.shape[0], df.shape[1])
    return df


# ============================================================================
# WSI h5 loaders (mean-pooled patch embeddings)
# ============================================================================

def _extract_patient_id_from_h5(filename: str) -> str:
    """Extract patient ID from h5 filename.

    Examples:
        LymphNode_HE_001.h5 → "001"
        PrimaryTumor_HE_003.h5 → "003"

    Falls back to stripping the .h5 extension if no pattern matches.
    """
    stem = Path(filename).stem
    # Match trailing numeric ID after the last underscore
    match = re.search(r"_(\d+)$", stem)
    if match:
        return match.group(1)
    return stem


def load_wsi_h5_paths(h5_dir: Path) -> Optional[Dict[str, Path]]:
    """Index .h5 files in a directory by patient_id without reading features.

    Used for attention-MIL aggregation: defer the patch read to dataset
    __getitem__ time so we can sample K patches per epoch.

    Returns
    -------
    Dict {patient_id: h5_path} or None if directory missing / empty.
    """
    h5_dir = Path(h5_dir)
    if not h5_dir.exists():
        logger.warning("WSI h5 directory not found: %s", h5_dir)
        return None
    out: Dict[str, Path] = {}
    for fpath in sorted(h5_dir.glob("*.h5")):
        pid = _extract_patient_id_from_h5(fpath.name)
        out[pid] = fpath
    if not out:
        logger.warning("No .h5 files found in %s", h5_dir)
        return None
    logger.info("Indexed WSI h5 paths from %s — %d patients", h5_dir, len(out))
    return out


def load_wsi_primary_tumor_paths(base_dir: Path) -> Optional[Dict[str, Path]]:
    """Index PrimaryTumor h5 files across site sub-folders by patient_id."""
    base_dir = Path(base_dir)
    if not base_dir.exists():
        logger.warning("WSI PrimaryTumor directory not found: %s", base_dir)
        return None
    out: Dict[str, Path] = {}
    for sub in sorted(base_dir.iterdir()):
        if not sub.is_dir():
            continue
        h5_subdir = sub / "h5_files"
        if not h5_subdir.exists():
            continue
        for fpath in sorted(h5_subdir.glob("*.h5")):
            pid = _extract_patient_id_from_h5(fpath.name)
            if pid not in out:  # keep first occurrence (matches mean-pool loader)
                out[pid] = fpath
    if not out:
        logger.warning("No .h5 files found under %s", base_dir)
        return None
    logger.info("Indexed PrimaryTumor h5 paths — %d unique patients", len(out))
    return out


def load_wsi_h5_dir(h5_dir: Path) -> Optional[pd.DataFrame]:
    """Load all .h5 files from a single directory, mean-pool patches.

    Each .h5 file must contain a ``features`` dataset of shape
    ``(n_patches, embed_dim)``.  The patient-level embedding is the
    mean across all patches.

    Parameters
    ----------
    h5_dir : directory containing .h5 files.

    Returns
    -------
    DataFrame indexed by patient_id, columns = embedding dimensions.
    None if directory missing or no valid h5 files found.
    """
    import h5py

    h5_dir = Path(h5_dir)
    if not h5_dir.exists():
        logger.warning("WSI h5 directory not found: %s", h5_dir)
        return None

    h5_files = sorted(h5_dir.glob("*.h5"))
    if not h5_files:
        logger.warning("No .h5 files found in %s", h5_dir)
        return None

    records: Dict[str, np.ndarray] = {}
    embed_dim = None

    for fpath in h5_files:
        try:
            with h5py.File(fpath, "r") as f:
                if "features" not in f:
                    logger.debug("Skipping %s: no 'features' dataset", fpath.name)
                    continue
                features = f["features"][:]  # (n_patches, embed_dim)
                if features.ndim != 2:
                    logger.debug("Skipping %s: features.ndim=%d", fpath.name, features.ndim)
                    continue

                pid = _extract_patient_id_from_h5(fpath.name)
                mean_embed = features.mean(axis=0).astype(np.float32)
                records[pid] = mean_embed

                if embed_dim is None:
                    embed_dim = features.shape[1]
        except Exception as e:
            logger.debug("Skipping %s: %s", fpath.name, e)

    if not records:
        logger.warning("No valid h5 embeddings loaded from %s", h5_dir)
        return None

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "patient_id"
    df.columns = [f"wsi_{i}" for i in range(df.shape[1])]
    logger.info(
        "Loaded WSI h5 embeddings from %s — %d patients × %d dims",
        h5_dir, df.shape[0], df.shape[1],
    )
    return df


def load_wsi_primary_tumor(base_dir: Path) -> Optional[pd.DataFrame]:
    """Load WSI PrimaryTumor embeddings from site-specific subdirectories.

    The PrimaryTumor directory contains sub-folders per anatomical site,
    each with an ``h5_files/`` subdirectory:

        WSI_PrimaryTumor/
        ├── WSI_PrimaryTumor_CUP/h5_files/
        ├── WSI_PrimaryTumor_Hypopharynx/h5_files/
        ├── WSI_PrimaryTumor_Larynx/h5_files/
        ├── WSI_PrimaryTumor_OralCavity/h5_files/
        ├── WSI_PrimaryTumor_Oropharynx_Part1/h5_files/
        └── WSI_PrimaryTumor_Oropharynx_Part2/h5_files/

    All patients are merged into a single DataFrame.  If a patient
    appears in multiple subdirectories, only the first occurrence is kept.

    Returns
    -------
    DataFrame indexed by patient_id, or None.
    """
    base_dir = Path(base_dir)
    if not base_dir.exists():
        logger.warning("WSI PrimaryTumor directory not found: %s", base_dir)
        return None

    all_dfs: List[pd.DataFrame] = []

    # Find all h5_files subdirectories under any site folder
    for sub in sorted(base_dir.iterdir()):
        if not sub.is_dir():
            continue
        h5_subdir = sub / "h5_files"
        if h5_subdir.exists():
            df = load_wsi_h5_dir(h5_subdir)
            if df is not None:
                logger.info("  PrimaryTumor sub-site %s: %d patients", sub.name, len(df))
                all_dfs.append(df)

    if not all_dfs:
        logger.warning("No PrimaryTumor h5 embeddings found under %s", base_dir)
        return None

    # Concatenate and deduplicate (keep first occurrence)
    merged = pd.concat(all_dfs)
    merged = merged[~merged.index.duplicated(keep="first")]
    merged.index.name = "patient_id"
    logger.info(
        "PrimaryTumor total: %d unique patients × %d dims",
        merged.shape[0], merged.shape[1],
    )
    return merged


# ============================================================================
# Feature engineering helpers
# ============================================================================

# Clinical features used as *input* to the model (not targets).
# Survival time and event indicator are targets, not features.
CLINICAL_TARGET_COLS = [
    "survival_status", "survival_months",
    "recurrence", "time_to_recurrence_months",
]

# Post-baseline / follow-up columns. These record events that happen AFTER
# diagnosis (the outcome we're predicting or intermediate events leading to
# it), so using them as features leaks the target. Always excluded.
#   - days_to_last_information is used directly as the duration target y.
#   - survival_status_with_cause is a finer-grained mortality outcome.
#   - progress/metastasis/recurrence timing columns record events during
#     follow-up that are themselves manifestations of disease progression.
POST_BASELINE_LEAKY_COLS = [
    "survival_status_with_cause",
    "days_to_last_information",
    "days_to_recurrence",
    "progress_1", "days_to_progress_1",
    "progress_2", "days_to_progress_2",
    "metastasis_1_locations", "days_to_metastasis_1",
    "metastasis_2_locations", "days_to_metastasis_2",
    "metastasis_3_locations", "days_to_metastasis_3",
    "metastasis_4_locations", "days_to_metastasis_4",
]

# Adjuvant-therapy record. Decided weeks after diagnosis, so known at
# prediction time in a retrospective setting, but mixes treatment effect
# with clinical judgement about prognosis. Excluded only in strict
# baseline-only mode.
ADJUVANT_COLS = [
    "adjuvant_treatment_intent",
    "adjuvant_radiotherapy", "adjuvant_radiotherapy_modality",
    "adjuvant_systemic_therapy", "adjuvant_systemic_therapy_modality",
    "adjuvant_radiochemotherapy",
]

# Columns that are clearly IDs or free text (not useful as tabular features).
_DROP_COLS = {"patient_id", "id"}


def _select_feature_columns(df: pd.DataFrame, exclude: Set[str]) -> List[str]:
    """Select columns suitable as features (exclude targets and IDs)."""
    return [
        c for c in df.columns
        if c.lower() not in {e.lower() for e in exclude}
        and c.lower() not in _DROP_COLS
    ]


def _encode_mixed_frame(
    df: pd.DataFrame,
    columns: List[str],
    fit_ids: List[str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Encode a DataFrame with mixed numeric / categorical columns.

    * Numeric columns → StandardScaler (fit on ``fit_ids``).
    * Categorical / object columns → one-hot encoding (categories from ``fit_ids``).
    * Missing values → filled with 0 after encoding.

    Returns (encoded_df, fit_info_dict).
    """
    sub = df[columns].copy()

    numeric_cols = sub.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in columns if c not in numeric_cols]

    fit_info: Dict[str, Any] = {"numeric_cols": numeric_cols, "cat_cols": cat_cols}

    # --- Numeric ---
    if numeric_cols:
        scaler = StandardScaler()
        train_mask = sub.index.isin(fit_ids)
        scaler.fit(sub.loc[train_mask, numeric_cols].fillna(0))
        sub[numeric_cols] = scaler.transform(sub[numeric_cols].fillna(0))
        fit_info["scaler"] = scaler
    else:
        fit_info["scaler"] = None

    # --- Categorical (one-hot) ---
    if cat_cols:
        # Ensure consistent categories by fitting on train
        sub_train = sub.loc[sub.index.isin(fit_ids)]
        sub = pd.get_dummies(sub, columns=cat_cols, dummy_na=True)
        # Keep only columns that appeared in training
        train_encoded = pd.get_dummies(sub_train, columns=cat_cols, dummy_na=True)
        missing_cols = set(train_encoded.columns) - set(sub.columns)
        for mc in missing_cols:
            sub[mc] = 0
        # Drop columns not seen in training
        sub = sub[[c for c in sub.columns if c in train_encoded.columns or c in numeric_cols]]
        fit_info["onehot_columns"] = list(train_encoded.columns)

    sub = sub.fillna(0).astype(np.float32)
    return sub, fit_info


# ============================================================================
# Survival target extraction
# ============================================================================

def _build_rfs_targets(clinical_df: pd.DataFrame) -> pd.DataFrame:
    """Build RFS (recurrence-free survival) targets in months from first treatment.

    Event = first occurrence of {recurrence, metastasis_1, progress_1, death}.
    Censored time = days_to_last_information − days_to_first_treatment.
    Patients without ``days_to_first_treatment`` and patients whose first
    event predates treatment (negative duration) are dropped.
    """
    required = {"days_to_first_treatment", "days_to_last_information", "survival_status"}
    missing = required - set(clinical_df.columns)
    if missing:
        raise ValueError(f"RFS targets require columns: {missing}")

    days_to_tx = pd.to_numeric(clinical_df["days_to_first_treatment"], errors="coerce")
    days_to_last_info = pd.to_numeric(clinical_df["days_to_last_information"], errors="coerce")
    surv_status = clinical_df["survival_status"].astype(str).str.strip().str.lower()
    is_deceased = surv_status == "deceased"

    def _col(name: str) -> pd.Series:
        if name in clinical_df.columns:
            return pd.to_numeric(clinical_df[name], errors="coerce")
        return pd.Series(np.nan, index=clinical_df.index)

    days_to_recur = _col("days_to_recurrence")
    days_to_met = _col("days_to_metastasis_1")
    days_to_prog = _col("days_to_progress_1")
    days_to_death = pd.Series(
        np.where(is_deceased, days_to_last_info, np.nan),
        index=clinical_df.index,
    )

    candidates = pd.concat(
        [days_to_recur, days_to_met, days_to_prog, days_to_death], axis=1
    )
    days_to_first_event = candidates.min(axis=1, skipna=True)

    targets = pd.DataFrame(index=clinical_df.index)
    targets["event"] = days_to_first_event.notna().astype(int)
    duration_days = days_to_first_event.fillna(days_to_last_info) - days_to_tx
    targets["duration"] = duration_days / 30.4375  # to months

    n_total = len(targets)
    no_tx_mask = days_to_tx.isna()
    targets = targets.loc[~no_tx_mask]
    neg_mask = targets["duration"] < 0
    targets = targets.loc[~neg_mask]

    n_no_tx = int(no_tx_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_no_tx or n_neg:
        logger.info(
            "RFS: dropped %d (no days_to_first_treatment) + %d (negative duration); "
            "%d / %d patients kept.",
            n_no_tx, n_neg, len(targets), n_total,
        )
    return targets


def _build_disease_recurrence_targets(clinical_df: pd.DataFrame) -> pd.DataFrame:
    """Disease-only recurrence-free survival (deaths CENSORED).

    Event = first occurrence of {recurrence, metastasis_1, progress_1}.
    Deaths are NOT events (censored at days_to_last_information). This isolates
    tumor recurrence from deaths.
    """
    required = {"days_to_first_treatment", "days_to_last_information"}
    missing = required - set(clinical_df.columns)
    if missing:
        raise ValueError(f"disease-RFS targets require columns: {missing}")

    days_to_tx = pd.to_numeric(clinical_df["days_to_first_treatment"], errors="coerce")
    days_to_last_info = pd.to_numeric(clinical_df["days_to_last_information"], errors="coerce")

    def _col(name: str) -> pd.Series:
        if name in clinical_df.columns:
            return pd.to_numeric(clinical_df[name], errors="coerce")
        return pd.Series(np.nan, index=clinical_df.index)

    candidates = pd.concat(
        [_col("days_to_recurrence"), _col("days_to_metastasis_1"), _col("days_to_progress_1")],
        axis=1,
    )  # NOTE: death deliberately excluded
    days_to_first_event = candidates.min(axis=1, skipna=True)

    targets = pd.DataFrame(index=clinical_df.index)
    targets["event"] = days_to_first_event.notna().astype(int)
    duration_days = days_to_first_event.fillna(days_to_last_info) - days_to_tx
    targets["duration"] = duration_days / 30.4375  # to months

    n_total = len(targets)
    no_tx_mask = days_to_tx.isna()
    targets = targets.loc[~no_tx_mask]
    neg_mask = targets["duration"] < 0
    targets = targets.loc[~neg_mask]
    if int(no_tx_mask.sum()) or int(neg_mask.sum()):
        logger.info(
            "disease-RFS: dropped %d (no days_to_first_treatment) + %d (negative duration); "
            "%d / %d patients kept.",
            int(no_tx_mask.sum()), int(neg_mask.sum()), len(targets), n_total,
        )
    return targets


def extract_survival_targets(
    clinical_df: pd.DataFrame,
    n_time_bins: int = 20,
    train_ids: Optional[List[str]] = None,
    competing_risk: str = "censor",
    target_kind: str = "os",
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Extract (event, duration) and discretize into time bins.

    Parameters
    ----------
    clinical_df : raw clinical DataFrame (must contain survival columns).
    n_time_bins : number of discrete time intervals.
    train_ids : if given, bin edges are computed on train only.
    competing_risk : how to handle ``survival_status_with_cause ==
        "deceased not tumor specific"`` rows. ``"censor"`` (default) flips
        their event indicator to 0 while keeping the duration. ``"drop"``
        removes them entirely. ``"keep"`` is the legacy behavior (event=1).
        Only applied when ``target_kind == "os"``; ignored for RFS (any
        death counts as an event regardless of cause).
    target_kind : ``"os"`` (default) for overall survival from diagnosis,
        ``"rfs"`` for recurrence-free survival from first treatment.

    Returns
    -------
    targets_df : DataFrame with columns [event, duration, time_bin]
    bin_edges : 1-D array of bin edges (length n_time_bins + 1)
    """
    if competing_risk not in ("censor", "drop", "keep"):
        raise ValueError(
            f"competing_risk must be one of 'censor'/'drop'/'keep', "
            f"got {competing_risk!r}"
        )
    if target_kind not in ("os", "rfs", "rfs_disease"):
        raise ValueError(
            f"target_kind must be 'os', 'rfs', or 'rfs_disease', got {target_kind!r}"
        )

    if target_kind in ("rfs", "rfs_disease"):
        if target_kind == "rfs":
            targets = _build_rfs_targets(clinical_df)
        else:
            targets = _build_disease_recurrence_targets(clinical_df)
        if competing_risk != "keep":
            logger.info(
                "target_kind=%s: competing_risk=%r is ignored (recurrence endpoints "
                "handle death directly: 'rfs' counts any death as an event, "
                "'rfs_disease' censors death).", target_kind, competing_risk,
            )
        return _discretize_targets(targets, n_time_bins=n_time_bins, train_ids=train_ids)

    # --- target_kind == "os" ---
    # Identify the survival columns (HANCOCK uses various namings)
    event_col = duration_col = None
    duration_in_days = False

    for c in clinical_df.columns:
        cl = c.lower().replace(" ", "_")
        if cl in ("survival_status", "event", "vital_status", "status"):
            event_col = c
        if cl in ("survival_months", "survival_time", "time", "duration"):
            duration_col = c
        if cl == "days_to_last_information":
            duration_col = c
            duration_in_days = True

    if event_col is None or duration_col is None:
        raise ValueError(
            f"Cannot find survival columns. Available: {list(clinical_df.columns)}"
        )

    targets = pd.DataFrame(index=clinical_df.index)
    raw_event = clinical_df[event_col]
    targets["duration"] = pd.to_numeric(clinical_df[duration_col], errors="coerce")

    # Convert days -> months so all downstream code works in a consistent unit
    if duration_in_days:
        targets["duration"] = targets["duration"] / 30.4375
        logger.info("Converted duration from days to months (/ 30.4375).")

    # --- Map event to binary {0, 1} ---
    # Try string mapping first (HANCOCK uses "living"/"deceased")
    if raw_event.dtype == object:
        str_mapping = {
            "alive": 0, "dead": 1,
            "living": 0, "deceased": 1,
        }
        targets["event"] = raw_event.str.lower().str.strip().map(str_mapping)
    else:
        targets["event"] = pd.to_numeric(raw_event, errors="coerce")
        unique_events = targets["event"].dropna().unique()
        if 2 in unique_events:
            # Numeric status: 1 = alive, 2 = dead
            targets["event"] = (targets["event"] == 2).astype(float)

    # --- Competing-risk handling ---
    if competing_risk != "keep" and "survival_status_with_cause" in clinical_df.columns:
        cause = clinical_df["survival_status_with_cause"].reindex(targets.index)
        non_tumor_mask = cause.astype(str).str.strip().str.lower() == "deceased not tumor specific"
        n_non_tumor = int(non_tumor_mask.sum())
        if n_non_tumor > 0:
            if competing_risk == "censor":
                targets.loc[non_tumor_mask, "event"] = 0
                logger.info(
                    "Competing-risk handling=censor: flipped event 1→0 for %d "
                    "non-tumor-specific deaths (kept their durations).",
                    n_non_tumor,
                )
            elif competing_risk == "drop":
                targets = targets.loc[~non_tumor_mask]
                logger.info(
                    "Competing-risk handling=drop: removed %d non-tumor-specific deaths.",
                    n_non_tumor,
                )

    # Drop rows without valid survival info
    targets = targets.dropna(subset=["event", "duration"])
    targets["event"] = targets["event"].astype(int)

    return _discretize_targets(targets, n_time_bins=n_time_bins, train_ids=train_ids)


def _discretize_targets(
    targets: pd.DataFrame,
    n_time_bins: int = 20,
    train_ids: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Quantile-bin durations using train durations only and attach ``time_bin``."""
    targets = targets.dropna(subset=["event", "duration"]).copy()
    targets["event"] = targets["event"].astype(int)

    durations = targets["duration"].values
    if train_ids is not None:
        train_durations = targets.loc[targets.index.isin(train_ids), "duration"].values
    else:
        train_durations = durations

    percentiles = np.linspace(0, 100, n_time_bins + 1)
    bin_edges = np.percentile(train_durations[~np.isnan(train_durations)], percentiles)
    bin_edges = np.unique(bin_edges)
    bin_edges[-1] = bin_edges[-1] + 1e-6

    time_bins = np.digitize(durations, bin_edges[1:])
    time_bins = np.clip(time_bins, 0, len(bin_edges) - 2)
    targets["time_bin"] = time_bins

    logger.info(
        "Survival targets: %d patients, %d events (%.1f%%), "
        "median duration=%.1f, %d time bins.",
        len(targets),
        targets["event"].sum(),
        100 * targets["event"].mean(),
        targets["duration"].median(),
        len(bin_edges) - 1,
    )
    return targets, bin_edges


# ============================================================================
# FeatureStore: assembled, ready-to-use feature matrices
# ============================================================================

@dataclass
class FeatureStore:
    """Container for all preprocessed feature matrices and targets.

    Every attribute is a DataFrame/array indexed/aligned by patient ID (str).
    For attention-MIL WSI aggregation, ``wsi_*_paths`` hold per-patient h5
    paths and the corresponding ``wsi_*`` DataFrame is None.
    """
    clinicopathological_features: Optional[pd.DataFrame] = None
    wsi_lymphnode: Optional[pd.DataFrame] = None
    wsi_primary_tumor: Optional[pd.DataFrame] = None
    wsi_lymphnode_paths: Optional[Dict[str, Path]] = None
    wsi_primary_tumor_paths: Optional[Dict[str, Path]] = None
    targets: Optional[pd.DataFrame] = None   # event, duration, time_bin
    bin_edges: Optional[np.ndarray] = None

    # Metadata for reporting
    n_clinicopathological: int = 0
    n_wsi_lymphnode: int = 0
    n_wsi_primary_tumor: int = 0

    @property
    def all_patient_ids(self) -> Set[str]:
        ids: Set[str] = set()
        for attr in (self.clinicopathological_features,
                     self.wsi_lymphnode, self.wsi_primary_tumor, self.targets):
            if attr is not None and hasattr(attr, "index"):
                ids.update(attr.index.astype(str))
        for d in (self.wsi_lymphnode_paths, self.wsi_primary_tumor_paths):
            if d is not None:
                ids.update(d.keys())
        return ids


def build_feature_store(
    paths: Any,  # PathConfig
    train_ids: List[str],
    n_time_bins: int = 20,
    strict_baseline: bool = False,
    use_tma_cell_density: bool = True,
    competing_risk: str = "censor",
    target_kind: str = "os",
    use_wsi_lymphnode: bool = True,
    use_wsi_primary_tumor: bool = True,
    use_clinicopath: bool = True,
    wsi_aggregation: str = "mean",
    tma_only: bool = False,
) -> FeatureStore:
    """Build the complete FeatureStore from raw HANCOCK data.

    Normalization is fit **only** on ``train_ids``.

    Parameters
    ----------
    strict_baseline : if True, also drop adjuvant-therapy columns so the
        feature set is limited to information available strictly at the
        time of diagnosis / initial pathology report. Post-baseline
        follow-up columns (leakage) are always excluded regardless.
    use_tma_cell_density : if True and the configured CSV exists, append
        CD3/CD8 intratumoral and invasion-front density measurements as
        extra numeric columns on the clinicopathological frame.
    competing_risk : how to handle non-tumor-specific deaths in the OS
        target. See ``extract_survival_targets``.
    """
    store = FeatureStore()

    # --- Clinicopathological (merged clinical + pathological) ---
    clinical_path = Path(paths.clinical_json)
    path_path = Path(paths.pathological_json)

    if clinical_path.exists() and path_path.exists():
        clin_df = load_clinical(clinical_path)
        merged_df = load_clinicopathological(clinical_path, path_path)

        if tma_only and not use_tma_cell_density:
            logger.info(
                "tma_only=True forces use_tma_cell_density=True (was False)."
            )
            use_tma_cell_density = True

        tma_cols: List[str] = []
        if use_tma_cell_density:
            tma_cd_path = Path(getattr(paths, "tma_cell_density_csv", ""))
            tma_cd = load_tma_cell_density(tma_cd_path) if str(tma_cd_path) else None
            if tma_cd is not None:
                pre_cols = merged_df.shape[1]
                merged_df = merged_df.join(tma_cd, how="left")
                tma_cols = list(tma_cd.columns)
                logger.info(
                    "Appended TMA cell-density: clinicopath %d → %d cols, "
                    "%d/%d patients matched.",
                    pre_cols, merged_df.shape[1],
                    merged_df[tma_cd.columns].notna().any(axis=1).sum(),
                    merged_df.shape[0],
                )

        exclude = set(CLINICAL_TARGET_COLS) | set(POST_BASELINE_LEAKY_COLS)
        if strict_baseline:
            exclude |= set(ADJUVANT_COLS)
        feature_cols = _select_feature_columns(merged_df, exclude)
        if tma_only:
            if not tma_cols:
                raise ValueError(
                    "tma_only=True but no TMA cell-density columns were loaded "
                    f"(checked path: {getattr(paths, 'tma_cell_density_csv', '<none>')}). "
                    "Cannot build a TMA-only feature frame."
                )
            feature_cols = [c for c in feature_cols if c in tma_cols]
            logger.info(
                "tma_only=True: restricted clinicopath feature_cols to %d TMA columns: %s",
                len(feature_cols), feature_cols,
            )
        logger.info(
            "Clinicopathological feature selection: %d cols kept "
            "(strict_baseline=%s, tma_only=%s, excluded %d)",
            len(feature_cols), strict_baseline, tma_only,
            len(merged_df.columns) - len(feature_cols),
        )
        if use_clinicopath:
            cp_encoded, _ = _encode_mixed_frame(merged_df, feature_cols, train_ids)
            store.clinicopathological_features = cp_encoded
            store.n_clinicopathological = cp_encoded.shape[1]
            logger.info("Clinicopathological features: %d patients x %d dims", *cp_encoded.shape)
        else:
            logger.info("Clinicopathological features: SKIPPED (use_clinicopath=False)")

        # Survival targets come from clinical (before merge; same index)
        targets, bin_edges = extract_survival_targets(
            clin_df,
            n_time_bins=n_time_bins,
            train_ids=train_ids,
            competing_risk=competing_risk,
            target_kind=target_kind,
        )
        store.targets = targets
        store.bin_edges = bin_edges
    else:
        if not clinical_path.exists():
            logger.warning("Clinical JSON not found at %s", clinical_path)
        if not path_path.exists():
            logger.warning("Pathological JSON not found at %s", path_path)

    # --- WSI LymphNode ---
    if not use_wsi_lymphnode:
        logger.info("WSI LymphNode: SKIPPED (use_wsi_lymphnode=False)")
        ln_df = None
    elif wsi_aggregation == "attention_mil":
        ln_paths = load_wsi_h5_paths(Path(paths.wsi_lymphnode_dir))
        if ln_paths is not None:
            store.wsi_lymphnode_paths = ln_paths
            store.n_wsi_lymphnode = 1024  # UNI patch embedding dim
            logger.info("WSI LymphNode (attention_mil): %d patient h5 paths indexed", len(ln_paths))
        ln_df = None  # skip mean-pool branch below
    else:
        lymphnode_dir = Path(paths.wsi_lymphnode_dir)
        ln_df = load_wsi_h5_dir(lymphnode_dir)
    if ln_df is not None:
        scaler = StandardScaler()
        train_mask = ln_df.index.isin(train_ids)
        if train_mask.sum() > 0:
            scaler.fit(ln_df.loc[train_mask].values)
            ln_df = pd.DataFrame(
                scaler.transform(ln_df.values),
                index=ln_df.index,
                columns=ln_df.columns,
            )
        store.wsi_lymphnode = ln_df
        store.n_wsi_lymphnode = ln_df.shape[1]
        logger.info("WSI LymphNode: %d patients x %d dims", *ln_df.shape)

    # --- WSI PrimaryTumor ---
    if not use_wsi_primary_tumor:
        logger.info("WSI PrimaryTumor: SKIPPED (use_wsi_primary_tumor=False)")
        pt_df = None
    elif wsi_aggregation == "attention_mil":
        pt_paths = load_wsi_primary_tumor_paths(Path(paths.wsi_primary_tumor_dir))
        if pt_paths is not None:
            store.wsi_primary_tumor_paths = pt_paths
            store.n_wsi_primary_tumor = 1024
            logger.info("WSI PrimaryTumor (attention_mil): %d patient h5 paths indexed", len(pt_paths))
        pt_df = None
    else:
        pt_dir = Path(paths.wsi_primary_tumor_dir)
        pt_df = load_wsi_primary_tumor(pt_dir)
    if pt_df is not None:
        scaler = StandardScaler()
        train_mask = pt_df.index.isin(train_ids)
        if train_mask.sum() > 0:
            scaler.fit(pt_df.loc[train_mask].values)
            pt_df = pd.DataFrame(
                scaler.transform(pt_df.values),
                index=pt_df.index,
                columns=pt_df.columns,
            )
        store.wsi_primary_tumor = pt_df
        store.n_wsi_primary_tumor = pt_df.shape[1]
        logger.info("WSI PrimaryTumor: %d patients x %d dims", *pt_df.shape)

    return store
