"""Split handling module — single source of truth for train/val/test splits.

CRITICAL: HANCOCK's training and test split lives in ``dataset_split_in.json``.
This module loads that file, optionally carves a deterministic validation
set from the training IDs, and exposes disjoint ID lists.  No random
splitting is ever performed outside this module.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def load_split_file(split_path: str | Path) -> Dict[str, List[str]]:
    """Load the official HANCOCK split JSON.

    Supports two formats:
    - List format (actual HANCOCK data):
        ``[{"patient_id": "001", "dataset": "training"}, ...]``
        where ``dataset`` values are ``"training"`` and ``"test"``.
    - Dict format (legacy):
        ``{"train": ["001", ...], "test": ["045", ...]}``

    Returns
    -------
    dict  –  e.g. ``{"train": ["0001", ...], "test": ["0045", ...]}``
    """
    split_path = Path(split_path)
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_path}. "
            "Download DataSplits_DataDictionaries from the HANCOCK website."
        )
    with open(split_path, "r") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        # HANCOCK list format: [{"patient_id": "001", "dataset": "training"}, ...]
        # Map "training" -> "train", everything else kept lowercase as-is.
        splits: Dict[str, List[str]] = {}
        for record in raw:
            key = record["dataset"].lower()
            if key == "training":
                key = "train"
            splits.setdefault(key, []).append(str(record["patient_id"]))
    else:
        # Legacy dict format: {"train": [...], "test": [...]}
        splits = {k.lower(): [str(pid) for pid in v] for k, v in raw.items()}

    logger.info("Loaded split file %s  — keys: %s", split_path, list(splits.keys()))
    return splits


def get_splits(
    split_path: str | Path,
    val_fraction: float = 0.15,
    val_seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """Return deterministic (train_ids, val_ids, test_ids).

    If the split file already contains a ``"val"`` / ``"validation"`` key it
    is used directly.  Otherwise a fixed fraction of the official training IDs
    is carved out using a seeded shuffle.

    Parameters
    ----------
    split_path : path to the JSON split file.
    val_fraction : share of the original training set used for validation
                   (only when no explicit val key is present).
    val_seed : seed for the deterministic val carve-out.

    Returns
    -------
    (train_ids, val_ids, test_ids) — disjoint string lists.
    """
    splits = load_split_file(split_path)

    # --- Identify test IDs --------------------------------------------------
    test_ids: List[str] = splits.get("test", [])
    if not test_ids:
        raise ValueError("Split file must contain a 'test' key.")

    # --- Identify train + val IDs -------------------------------------------
    val_key = None
    for candidate in ("val", "validation"):
        if candidate in splits:
            val_key = candidate
            break

    if val_key is not None:
        train_ids = splits["train"]
        val_ids = splits[val_key]
        logger.info("Using explicit validation key '%s' from split file.", val_key)
    else:
        # Deterministic carve-out from training IDs
        all_train = sorted(splits["train"])  # sort for reproducibility
        rng = np.random.RandomState(val_seed)
        perm = rng.permutation(len(all_train))
        n_val = max(1, int(len(all_train) * val_fraction))
        val_indices = set(perm[:n_val].tolist())
        train_ids = [pid for i, pid in enumerate(all_train) if i not in val_indices]
        val_ids = [pid for i, pid in enumerate(all_train) if i in val_indices]
        logger.info(
            "No explicit val key — carved %d val patients from %d train "
            "(fraction=%.2f, seed=%d).",
            len(val_ids), len(all_train), val_fraction, val_seed,
        )

    # --- Disjointness assertion ---------------------------------------------
    _assert_disjoint(train_ids, val_ids, test_ids)

    logger.info(
        "Split sizes  —  train=%d  val=%d  test=%d",
        len(train_ids), len(val_ids), len(test_ids),
    )
    return train_ids, val_ids, test_ids


def _assert_disjoint(
    train_ids: List[str],
    val_ids: List[str],
    test_ids: List[str],
) -> None:
    """Fail loudly if there is any overlap between splits."""
    s_train, s_val, s_test = set(train_ids), set(val_ids), set(test_ids)
    overlap_tv = s_train & s_val
    overlap_tt = s_train & s_test
    overlap_vt = s_val & s_test
    if overlap_tv or overlap_tt or overlap_vt:
        msg = (
            "DATA LEAKAGE DETECTED — splits are not disjoint!\n"
            f"  train ∩ val  = {len(overlap_tv)} patients\n"
            f"  train ∩ test = {len(overlap_tt)} patients\n"
            f"  val   ∩ test = {len(overlap_vt)} patients"
        )
        raise RuntimeError(msg)
