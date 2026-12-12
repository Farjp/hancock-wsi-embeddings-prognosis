"""Feature alignment — intersect modalities and report coverage.

This module answers the question: *how many patients have all four
modalities available?*  It also provides the ``filter_ids_to_complete``
helper that restricts a FeatureStore to a given set of patient IDs.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from hancock_prognosis.data.preprocessing import FeatureStore

logger = logging.getLogger(__name__)


def modality_availability(store: FeatureStore) -> Dict[str, Set[str]]:
    """Return the set of patient IDs available for each modality.

    For WSI modalities, either the mean-pooled DataFrame OR the
    path index (attention-MIL mode) counts as availability.
    """
    avail: Dict[str, Set[str]] = {}
    if store.clinicopathological_features is not None:
        avail["clinicopathological"] = set(store.clinicopathological_features.index)
    if store.wsi_lymphnode is not None:
        avail["wsi_lymphnode"] = set(store.wsi_lymphnode.index)
    elif store.wsi_lymphnode_paths is not None:
        avail["wsi_lymphnode"] = set(store.wsi_lymphnode_paths.keys())
    if store.wsi_primary_tumor is not None:
        avail["wsi_primary_tumor"] = set(store.wsi_primary_tumor.index)
    elif store.wsi_primary_tumor_paths is not None:
        avail["wsi_primary_tumor"] = set(store.wsi_primary_tumor_paths.keys())
    if store.targets is not None:
        avail["targets"] = set(store.targets.index)
    return avail


def complete_case_ids(store: FeatureStore) -> Set[str]:
    """Return patient IDs that have *all* available modalities + targets."""
    avail = modality_availability(store)
    if not avail:
        return set()
    return set.intersection(*avail.values())


def report_alignment(
    store: FeatureStore,
    train_ids: List[str],
    val_ids: List[str],
    test_ids: List[str],
) -> Dict[str, int]:
    """Print a detailed data-availability report (mandatory before training).

    Returns a summary dict for programmatic use.
    """
    avail = modality_availability(store)
    cc = complete_case_ids(store)

    report_lines = [
        "",
        "=" * 60,
        "  DATA ALIGNMENT REPORT",
        "=" * 60,
    ]

    for mod, ids in avail.items():
        report_lines.append(f"  {mod:20s}: {len(ids):>5d} patients")

    report_lines.append("-" * 60)
    report_lines.append(f"  Complete-case (all modalities): {len(cc):>5d} patients")
    report_lines.append("-" * 60)

    summary: Dict[str, int] = {}
    for split_name, split_ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        n_split = len(split_ids)
        n_avail = len(cc & set(split_ids))
        n_drop = n_split - n_avail
        pct_drop = 100 * n_drop / max(n_split, 1)
        report_lines.append(
            f"  {split_name:>5s}: {n_split:>4d} total -> {n_avail:>4d} retained  "
            f"({n_drop:>3d} dropped, {pct_drop:.1f}%)"
        )
        summary[f"{split_name}_total"] = n_split
        summary[f"{split_name}_retained"] = n_avail

    report_lines.append("=" * 60)

    report_text = "\n".join(report_lines)
    logger.info(report_text)
    print(report_text)

    return summary


def filter_ids_to_complete(
    patient_ids: List[str],
    store: FeatureStore,
) -> List[str]:
    """Keep only patient IDs present in all modalities and targets."""
    cc = complete_case_ids(store)
    return [pid for pid in patient_ids if pid in cc]
