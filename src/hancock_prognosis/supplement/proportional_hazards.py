"""Test of proportional hazards for the Cox models of cancer-specific survival.

Grambsch-Therneau test of the scaled Schoenfeld residuals (lifelines), against
the rank of the event time, for three Cox models:

  M1  Five covariates (age, T category, nodal status, sex, tumor site) in all
      patients with complete values (608 patients, 101 deaths recorded as
      tumor-specific); non-tumor deaths are censored.
  M2  The same covariates plus HPV status (p16), in the patients tested for
      HPV; covariates without variation in these patients are dropped.
  M3  All encoded Clin+Path features that vary across the patients (penalty 1,
      no principal components), in the training and test patients and again in
      the patients that seed 42 sets aside for validation.

For each model: the test statistic and p of every covariate, and a global test
(the sum of the covariates' statistics against a chi-squared distribution).

Paper: Note S3, last paragraph.
Output: results/proportional_hazards/ph_results.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

from hancock_prognosis.data.splits import get_splits
from hancock_prognosis.data.preprocessing import build_feature_store
from hancock_prognosis.paths import load_config, results_dir

OUT_DIR = results_dir("proportional_hazards")

COX_PENALIZER = 1.0
PARSIMONIOUS_FEATURES = ["age_z", "t_stage_binary", "n_stage_binary",
                         "sex_male", "site_opc"]
FEATURE_LABELS = {
    "age_z": "Age (z-scored)",
    "t_stage_binary": "T-stage (T3/T4 vs T1/T2)",
    "n_stage_binary": "N-stage (N+ vs N0)",
    "sex_male": "Sex (male vs female)",
    "site_opc": "Site (OPC vs non-OPC)",
    "hpv_positive": "HPV-positive",
}

# ============================================================================
# Data loading  (the same as in competing_risks.py)
# ============================================================================

def load_raw_data():
    cfg = load_config("css")
    clinical = json.loads(Path(cfg.paths.clinical_json).read_text())
    patho = json.loads(Path(cfg.paths.pathological_json).read_text())
    df_c = pd.DataFrame(clinical).set_index("patient_id")
    df_p = pd.DataFrame(patho).set_index("patient_id")
    df = df_c.join(df_p, how="inner")
    split_list = json.loads(Path(cfg.paths.split_file).read_text())
    train_ids = sorted({s["patient_id"] for s in split_list if s["dataset"] == "training"})
    test_ids = sorted({s["patient_id"] for s in split_list if s["dataset"] == "test"})
    return df, train_ids, test_ids


def encode_outcome(df):
    cause = df["survival_status_with_cause"].astype(str).str.strip().str.lower()
    duration = pd.to_numeric(df["days_to_last_information"], errors="coerce") / 30.4375
    event_cr = pd.Series(0, index=df.index, dtype=int)
    event_cr[cause == "deceased tumor specific"] = 1
    event_cr[cause == "deceased not tumor specific"] = 2
    out = pd.DataFrame({
        "duration_months": duration,
        "event_cr": event_cr,
        "event_cs": (event_cr == 1).astype(int),
    }, index=df.index)
    return out.dropna(subset=["duration_months"]).loc[lambda d: d["duration_months"] > 0]


def _parse_t(s):
    if pd.isna(s):
        return np.nan
    s = str(s).strip().upper()
    if s in ("TX", ""):
        return np.nan
    for low in ("PT1", "PT2", "T1", "T2"):
        if s.startswith(low):
            return 0.0
    for high in ("PT3", "PT4", "T3", "T4"):
        if s.startswith(high):
            return 1.0
    return np.nan


def _parse_n(s):
    if pd.isna(s):
        return np.nan
    s = str(s).strip().upper()
    if s in ("NX", ""):
        return np.nan
    normalized = s.replace("P", "").replace("N", "")
    try:
        num = int(normalized[0]) if normalized else -1
        return 0.0 if num == 0 else 1.0
    except (ValueError, IndexError):
        return np.nan


def encode_parsimonious_features(df, train_ids):
    feat = pd.DataFrame(index=df.index)
    feat["t_stage_binary"] = df["pT_stage"].apply(_parse_t)
    feat["n_stage_binary"] = df["pN_stage"].apply(_parse_n)
    feat["sex_male"] = df["sex"].str.lower().map({"male": 1.0, "female": 0.0})
    feat["site_opc"] = (
        df["primary_tumor_site"].astype(str).str.strip().str.lower() == "oropharynx"
    ).astype(float)
    feat["age_raw"] = pd.to_numeric(df["age_at_initial_diagnosis"], errors="coerce")
    train_age = feat.loc[feat.index.isin(train_ids), "age_raw"]
    feat["age_z"] = (feat["age_raw"] - float(train_age.mean())) / float(train_age.std())
    feat["hpv_positive"] = (
        df["hpv_association_p16"].astype(str).str.strip().str.lower() == "positive"
    ).astype(float)
    return feat


# ============================================================================
# Cox fitting helpers
# ============================================================================

def build_cox_df(feat, outcome, features, ids=None):
    """Merge features with the cancer-specific survival outcome; return the patients with complete values."""
    if ids is not None:
        feat = feat.loc[feat.index.isin(ids)]
        outcome = outcome.loc[outcome.index.isin(ids)]
    merged = feat[features].join(
        outcome[["duration_months", "event_cs"]], how="inner"
    ).dropna()
    return merged


def fit_cox(df, features, penalizer=COX_PENALIZER):
    # Drop near-zero-variance columns so Newton-Raphson doesn't diverge
    var = df[features].var(axis=0)
    good_features = [f for f in features if var[f] > 1e-8]
    dropped = [f for f in features if f not in good_features]
    if dropped:
        print(f"     [fit_cox] dropped near-zero-variance features: {dropped}")
    fit_df = df[good_features + ["duration_months", "event_cs"]].dropna()
    cph = CoxPHFitter(penalizer=penalizer)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph.fit(fit_df, duration_col="duration_months",
                event_col="event_cs", show_progress=False)
    return cph, good_features, fit_df, dropped


# ============================================================================
# PH diagnostics
# ============================================================================

def run_ph_test(cph, df, model_id, features, time_transform="rank"):
    """Run Grambsch-Therneau PH test; return dict with results."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph_result = proportional_hazard_test(
            cph, df, time_transform=time_transform
        )
    summary = ph_result.summary
    rows = []
    for cov in features:
        if cov in summary.index:
            row = summary.loc[cov]
            rows.append({
                "covariate": cov,
                "label": FEATURE_LABELS.get(cov, cov),
                "test_statistic": float(row["test_statistic"]),
                "p": float(row["p"]),
                "-log2(p)": float(row["-log2(p)"]),
            })
    # Global test: sum of chi-squared statistics, df = number of covariates
    global_stat = sum(r["test_statistic"] for r in rows)
    global_df = len(rows)
    from scipy import stats as sp_stats
    global_p = float(sp_stats.chi2.sf(global_stat, global_df))

    return {
        "model_id": model_id,
        "time_transform": time_transform,
        "n_total": int(len(df)),
        "n_events": int(df["event_cs"].sum()),
        "global_chi2": global_stat,
        "global_df": global_df,
        "global_p": global_p,
        "ph_assumption_violated_global": global_p < 0.05,
        "covariates": rows,
    }


# ============================================================================
# Full-feature model (M3)
# ============================================================================

def build_full_feature_cox_df(train_ids, test_ids):
    """Build full clinical feature set (no TMA, no PCA) for M3."""
    cfg = load_config("css")
    model = cfg.model
    all_ids = list(train_ids) + list(test_ids)
    store = build_feature_store(
        cfg.paths,
        train_ids=list(train_ids),
        n_time_bins=model.n_time_bins,
        strict_baseline=True,
        use_tma_cell_density=False,
        competing_risk=model.competing_risk,
        target_kind=model.target_kind,
        use_wsi_lymphnode=False,
        use_wsi_primary_tumor=False,
        use_clinicopath=True,
        wsi_aggregation="mean",
        tma_only=False,
    )
    feat_df = store.clinicopathological_features
    tgt_df = store.targets
    all_pids = [p for p in all_ids if p in feat_df.index and p in tgt_df.index]
    feat_sub = feat_df.loc[all_pids]
    tgt_sub = tgt_df.loc[all_pids]

    # Drop near-zero-variance columns
    var = feat_sub.var(axis=0)
    feat_sub = feat_sub.loc[:, var > 1e-8]
    features = list(feat_sub.columns)

    df = feat_sub.copy()
    df["duration_months"] = tgt_sub["duration"].values
    df["event_cs"] = tgt_sub["event"].astype(int).values
    df = df.dropna()
    return df, features


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 72)
    print("Test of proportional hazards for the Cox models of cancer-specific survival")
    print("=" * 72)

    df_raw, train_ids, test_ids = load_raw_data()
    outcome = encode_outcome(df_raw)
    feat = encode_parsimonious_features(df_raw, train_ids)

    all_results = []

    # ------------------------------------------------------------------
    # M1 — Parsimonious 5-feature Cox, all patients with complete values
    # ------------------------------------------------------------------
    print("\n[M1] Parsimonious 5-feature Cox — all patients with complete values")
    df_m1 = build_cox_df(feat, outcome, PARSIMONIOUS_FEATURES)
    print(f"     n={len(df_m1)}, events={int(df_m1['event_cs'].sum())}")
    cph_m1, feats_m1, df_m1, dropped_m1 = fit_cox(df_m1, PARSIMONIOUS_FEATURES)

    ph_m1 = run_ph_test(cph_m1, df_m1, model_id="M1_parsimonious",
                        features=feats_m1)
    ph_m1["dropped_features"] = dropped_m1
    ph_m1["model_label"] = "M1: Parsimonious Cox (5 features, full cohort)"
    all_results.append(ph_m1)
    print(f"     Global PH test: chi2={ph_m1['global_chi2']:.3f}, "
          f"df={ph_m1['global_df']}, p={ph_m1['global_p']:.4f} "
          f"({'VIOLATED' if ph_m1['ph_assumption_violated_global'] else 'OK'})")
    for r in ph_m1["covariates"]:
        flag = " *" if r["p"] < 0.05 else ""
        print(f"       {r['covariate']:22s}  stat={r['test_statistic']:6.3f}  p={r['p']:.4f}{flag}")

    # ------------------------------------------------------------------
    # M2 — 6-feature Cox (+HPV), HPV-tested subset
    # ------------------------------------------------------------------
    print("\n[M2] 6-feature Cox (+HPV) — HPV-tested patients only")
    hpv_features = PARSIMONIOUS_FEATURES + ["hpv_positive"]
    hpv_ids = feat.index[feat["hpv_positive"].notna() & (
        df_raw.loc[feat.index, "hpv_association_p16"].astype(str).str.strip().str.lower()
        .isin(["positive", "negative"])
    )].tolist()
    df_m2 = build_cox_df(feat, outcome, hpv_features, ids=hpv_ids)
    print(f"     n={len(df_m2)}, events={int(df_m2['event_cs'].sum())}")

    if len(df_m2) >= 20 and int(df_m2["event_cs"].sum()) >= 10:
        cph_m2, feats_m2, df_m2, dropped_m2 = fit_cox(df_m2, hpv_features)
        ph_m2 = run_ph_test(cph_m2, df_m2, model_id="M2_hpv",
                            features=feats_m2)
        ph_m2["dropped_features"] = dropped_m2
        if dropped_m2:
            print(f"     Note: {dropped_m2} dropped — zero variance in HPV-tested subset")
        ph_m2["model_label"] = "M2: Cox + HPV (HPV-tested subset)"
        all_results.append(ph_m2)
        print(f"     Global PH test: chi2={ph_m2['global_chi2']:.3f}, "
              f"df={ph_m2['global_df']}, p={ph_m2['global_p']:.4f} "
              f"({'VIOLATED' if ph_m2['ph_assumption_violated_global'] else 'OK'})")
        for r in ph_m2["covariates"]:
            flag = " *" if r["p"] < 0.05 else ""
            print(f"       {r['covariate']:22s}  stat={r['test_statistic']:6.3f}  p={r['p']:.4f}{flag}")
    else:
        ph_m2 = {"model_id": "M2_hpv", "skipped": True,
                 "reason": f"Insufficient events: n={len(df_m2)}, events={int(df_m2['event_cs'].sum())}"}
        all_results.append(ph_m2)
        print("     Skipped: insufficient events for PH test.")

    # ------------------------------------------------------------------
    # M3 — Full-feature (no PCA, no TMA) clinical Cox
    # ------------------------------------------------------------------
    print("\n[M3] Full-feature (no PCA) strict-baseline clinical Cox")
    cfg0 = load_config("css")
    _, val_ids, _ = get_splits(
        cfg0.paths.split_file,
        val_fraction=cfg0.model.val_fraction,
        val_seed=42,
    )
    fit_ids = list(train_ids) + list(val_ids)
    df_m3, features_m3 = build_full_feature_cox_df(fit_ids, test_ids)
    # Use all available patient IDs in the store (train+test)
    print(f"     n={len(df_m3)}, events={int(df_m3['event_cs'].sum())}, "
          f"features={len(features_m3)}")

    if len(features_m3) > 0 and int(df_m3["event_cs"].sum()) >= 10:
        cph_m3, feats_m3, df_m3, dropped_m3 = fit_cox(df_m3, features_m3, penalizer=1.0)
        ph_m3 = run_ph_test(cph_m3, df_m3, model_id="M3_full_features",
                            features=feats_m3)
        ph_m3["dropped_features"] = dropped_m3
        ph_m3["model_label"] = f"M3: Full-feature clinical Cox ({len(feats_m3)} features)"
        all_results.append(ph_m3)
        print(f"     Global PH test: chi2={ph_m3['global_chi2']:.3f}, "
              f"df={ph_m3['global_df']}, p={ph_m3['global_p']:.4f} "
              f"({'VIOLATED' if ph_m3['ph_assumption_violated_global'] else 'OK'})")
        n_sig = sum(1 for r in ph_m3["covariates"] if r["p"] < 0.05)
        print(f"     {n_sig}/{len(feats_m3)} covariates p<0.05 individually")
    else:
        ph_m3 = {"model_id": "M3_full_features", "skipped": True,
                 "reason": "No features available or too few events."}
        all_results.append(ph_m3)
        print("     Skipped: no features or too few events.")

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------
    json_path = OUT_DIR / "ph_results.json"
    json_path.write_text(json.dumps({
        "experiment": "proportional_hazards_tests",
        "method": "Grambsch-Therneau scaled Schoenfeld residuals (lifelines 0.30.3)",
        "time_transform": "rank",
        "significance_threshold": 0.05,
        "models": all_results,
    }, indent=2))
    print(f"\nJSON output: {json_path}")

    return all_results, json_path


if __name__ == "__main__":
    main()
