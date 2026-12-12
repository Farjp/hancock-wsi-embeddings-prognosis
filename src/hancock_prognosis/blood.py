"""Blood-biomarker preprocessing pipeline (shared across B1, B1-sens, B2, B3, B4).

Responsibilities
----------------
1. Coverage filter — keep analytes covered in >=60% of the matched cohort.
2. Timepoint aggregation — pick value at min |days_before_first_treatment|.
3. Outlier clipping — 1st/99th percentile from TRAINING fold only,
   applied to ratio-relevant analytes (Lymphocytes, Leukocytes,
   Granulocytes, Monocytes, Platelets) before derived markers.
4. Derived markers — NLR, PLR, LMR, Anemia_score (z-stats from train only).
5. Redundancy reduction — drop one of each near-collinear pair.
6. Median imputation + missingness indicators (medians from train only).

All preprocessing stats are fit on the supplied training fold and then
applied unchanged to validation and test folds. The returned ``Pipeline``
object encapsulates the fitted state so the same transform can be reused
for B1-sens / B2 / B3 / B4 without recomputation drift.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import json
import numpy as np
import pandas as pd

# Analytes whose absolute counts feed ratio derivatives; clip these on train.
RATIO_INPUTS = ["Lymphocytes", "Granulocytes", "Monocytes", "Platelets", "Leukocytes"]

# Anemia triad — z-scored on train, mean of negated z's.
ANEMIA_TRIAD = ["Hemoglobin", "Hematocrit", "Erythrocytes"]

# Redundancy: drop second member of each pair after derived markers are built.
REDUNDANT_DROP = ["Granulocytes", "Lymphocytes", "Erythrocytes", "Urea"]

# Excluded from the primary feature set due to <60% coverage.
EXCLUDED_PRIMARY = ["CRP"]


def load_blood_long(path: Path) -> pd.DataFrame:
    """Load blood_data.json as a long-format DataFrame.

    Columns: patient_id (str), value (float), analyte_name (str),
             days_before_first_treatment (int), group (str).
    """
    with open(path, "r") as f:
        records = json.load(f)
    df = pd.DataFrame(records)
    df["patient_id"] = df["patient_id"].astype(str)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    return df[["patient_id", "analyte_name", "value",
               "days_before_first_treatment", "group"]].copy()


def aggregate_nearest_day0(df_long: pd.DataFrame) -> pd.DataFrame:
    """Pivot long → wide; for each (patient, analyte), keep value at the
    timepoint with smallest abs(days_before_first_treatment)."""
    df = df_long.copy()
    df["abs_days"] = df["days_before_first_treatment"].abs()
    df = df.sort_values(
        ["patient_id", "analyte_name", "abs_days", "days_before_first_treatment"]
    )
    df = df.drop_duplicates(subset=["patient_id", "analyte_name"], keep="first")
    wide = df.pivot(index="patient_id", columns="analyte_name", values="value")
    wide.index = wide.index.astype(str)
    wide.columns.name = None
    return wide


def coverage_filter(wide: pd.DataFrame, cohort_ids: List[str],
                    min_fraction: float = 0.6) -> Tuple[List[str], List[str]]:
    """Return (retained, dropped) analyte names by patient coverage on cohort_ids."""
    sub = wide.reindex(index=cohort_ids)
    coverage = sub.notna().mean(axis=0)
    retained = sorted(coverage[coverage >= min_fraction].index.tolist())
    dropped = sorted(coverage[coverage < min_fraction].index.tolist())
    return retained, dropped


@dataclass
class BloodPipeline:
    """Fitted preprocessing state — produced by ``fit_pipeline``."""
    retained_analytes: List[str]
    dropped_analytes: List[str]
    coverage_table: Dict[str, float]
    clip_bounds: Dict[str, Tuple[float, float]]      # analyte -> (p1, p99)
    anemia_z_stats: Dict[str, Tuple[float, float]]   # analyte -> (mean, std)
    medians: Dict[str, float]                         # column -> train median
    final_columns: List[str]                          # post-redundancy + derived
    indicator_columns: List[str]                      # binary missingness cols


def _build_derived(df: pd.DataFrame, anemia_z_stats) -> pd.DataFrame:
    """Compute NLR / PLR / LMR / Anemia_score (after clipping)."""
    out = df.copy()
    eps = 1e-9
    if {"Granulocytes", "Lymphocytes"}.issubset(df.columns):
        out["NLR"] = df["Granulocytes"] / (df["Lymphocytes"] + eps)
    if {"Platelets", "Lymphocytes"}.issubset(df.columns):
        out["PLR"] = df["Platelets"] / (df["Lymphocytes"] + eps)
    if {"Lymphocytes", "Monocytes"}.issubset(df.columns):
        out["LMR"] = df["Lymphocytes"] / (df["Monocytes"] + eps)

    triad = [a for a in ANEMIA_TRIAD if a in df.columns and a in anemia_z_stats]
    if triad:
        zs = []
        for a in triad:
            mu, sd = anemia_z_stats[a]
            sd = sd if sd > 1e-9 else 1.0
            zs.append(-(df[a] - mu) / sd)        # negate: low value = worse
        out["Anemia_score"] = pd.concat(zs, axis=1).mean(axis=1)
    return out


def fit_pipeline(
    wide_raw: pd.DataFrame,
    train_ids: List[str],
    cohort_ids: List[str],
    min_coverage: float = 0.6,
    exclude_primary: List[str] = EXCLUDED_PRIMARY,
) -> BloodPipeline:
    """Fit clip bounds / z-stats / medians on training fold; pick analyte set
    using cohort-wide coverage. Returns a BloodPipeline ready for ``transform``."""
    # 1. Coverage filter on the matched cohort.
    retained, dropped = coverage_filter(wide_raw, cohort_ids, min_coverage)
    retained = [a for a in retained if a not in exclude_primary]
    dropped = sorted(set(dropped) | set(exclude_primary) & set(wide_raw.columns))
    coverage_table = wide_raw.reindex(index=cohort_ids).notna().mean(axis=0).to_dict()

    train_df = wide_raw.reindex(index=train_ids)[retained].copy()

    # 3. Clip bounds (1st / 99th percentile) — only for ratio inputs that survived.
    clip_bounds: Dict[str, Tuple[float, float]] = {}
    for a in RATIO_INPUTS:
        if a in train_df.columns:
            vals = train_df[a].dropna().values
            if len(vals) >= 5:
                p1, p99 = np.percentile(vals, [1, 99])
                clip_bounds[a] = (float(p1), float(p99))
                train_df[a] = train_df[a].clip(lower=p1, upper=p99)

    # 4a. Anemia z-stats (train only).
    anemia_z_stats: Dict[str, Tuple[float, float]] = {}
    for a in ANEMIA_TRIAD:
        if a in train_df.columns:
            v = train_df[a].dropna()
            if len(v) >= 5:
                anemia_z_stats[a] = (float(v.mean()), float(v.std(ddof=0)))

    # 4b. Compute derived on train (post-clip) so we have train medians for them.
    train_derived = _build_derived(train_df, anemia_z_stats)

    # 5. Drop redundant raw columns AFTER derived markers exist.
    keep_cols = [c for c in train_derived.columns if c not in REDUNDANT_DROP]
    train_final = train_derived[keep_cols].copy()

    # 6. Train medians for imputation.
    medians = {c: float(train_final[c].median(skipna=True)) for c in keep_cols}
    medians = {c: (m if not np.isnan(m) else 0.0) for c, m in medians.items()}

    indicator_columns = [f"{c}__missing" for c in keep_cols]
    final_columns = list(keep_cols) + indicator_columns

    return BloodPipeline(
        retained_analytes=retained,
        dropped_analytes=dropped,
        coverage_table={k: float(v) for k, v in coverage_table.items()},
        clip_bounds=clip_bounds,
        anemia_z_stats=anemia_z_stats,
        medians=medians,
        final_columns=final_columns,
        indicator_columns=indicator_columns,
    )


def transform(wide_raw: pd.DataFrame, ids: List[str],
              pipe: BloodPipeline) -> pd.DataFrame:
    """Apply the fitted pipeline to an arbitrary patient ID set.

    Output: DataFrame indexed by patient_id with ``pipe.final_columns``.
    All values are fully observed (NaNs imputed via train medians); per-feature
    binary missingness indicators are appended.
    """
    df = wide_raw.reindex(index=ids)[pipe.retained_analytes].copy()

    for a, (p1, p99) in pipe.clip_bounds.items():
        if a in df.columns:
            df[a] = df[a].clip(lower=p1, upper=p99)

    df = _build_derived(df, pipe.anemia_z_stats)
    raw_cols = [c for c in df.columns if c not in REDUNDANT_DROP]
    df = df[raw_cols].copy()

    indicators = df.isna().astype(np.float32)
    indicators.columns = [f"{c}__missing" for c in raw_cols]

    for c in raw_cols:
        if c in pipe.medians:
            df[c] = df[c].fillna(pipe.medians[c])
        else:
            df[c] = df[c].fillna(0.0)

    out = pd.concat([df, indicators], axis=1)
    expected = pipe.final_columns
    for c in expected:
        if c not in out.columns:
            out[c] = 0.0
    return out[expected].astype(np.float32)
