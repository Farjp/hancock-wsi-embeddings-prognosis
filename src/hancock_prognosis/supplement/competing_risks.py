"""Competing-risk check for cancer-specific survival: Fine-Gray models,
cause-specific Cox models and Aalen-Johansen cumulative incidence.

Non-cancer death is the competing event. Fine-Gray subdistribution hazard
models, fitted on an augmented data set (Geskus 2011: after a competing event,
a patient stays in the risk set with inverse-probability-of-censoring weights
G_c(T_i) / G_c(t_j)), are compared with cause-specific Cox models, in which
non-cancer deaths are censored.

  1. Five covariates (age, T category, nodal status, sex, tumor site) in the
     608 patients with complete values: cause-specific Cox hazard ratios and
     Fine-Gray subdistribution hazard ratios (penalty 1).
  2. All Clin+Path features, seed 42: concordance index in the test patients of
     the cause-specific Cox model and of the Fine-Gray model.
  3. Aalen-Johansen cumulative incidence of cancer death and of non-cancer
     death at 12, 24 and 60 months.
  4. Rows of the Fine-Gray data set (one per patient, plus the added rows of
     patients with a competing event).

Paper: Note S3.
Output: results/competing_risks/{cohort_competing_risk, parsimonious_cox,
        fine_gray_parsimonious, full_feature_cindex, aalen_johansen_cif,
        fine_gray_rows}.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler

from hancock_prognosis.data.splits import get_splits
from hancock_prognosis.data.preprocessing import build_feature_store
from hancock_prognosis.paths import load_config, results_dir

OUT_DIR = results_dir("competing_risks")

COX_PENALIZER = 1.0
PARSIMONIOUS_FEATURES = ["age_z", "t_stage_binary", "n_stage_binary", "sex_male", "site_opc"]


# ============================================================================
# Data loading
# ============================================================================

def load_raw_data():
    """Load and merge clinical + pathological data."""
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
    """Encode 3-category competing-risk outcome.

    Returns DataFrame with columns [duration_months, event_cr, event_cs]
      event_cr = 0: censored (living or unknown cause of death)
      event_cr = 1: deceased tumor specific (event of interest)
      event_cr = 2: deceased not tumor specific (competing event)
      event_cs = 1 if event_cr == 1, else 0 (cause-specific indicator)
    """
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
    out = out.dropna(subset=["duration_months"])
    out = out[out["duration_months"] > 0]
    return out


def encode_parsimonious_features(df, train_ids):
    """Encode 5-feature parsimonious clinical model.

    Age is z-scored using mean/std from train_ids only.
    Returns DataFrame indexed by patient_id.
    """
    def parse_t(s):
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

    def parse_n(s):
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

    feat = pd.DataFrame(index=df.index)
    feat["t_stage_binary"] = df["pT_stage"].apply(parse_t)
    feat["n_stage_binary"] = df["pN_stage"].apply(parse_n)
    feat["sex_male"] = df["sex"].str.lower().map({"male": 1.0, "female": 0.0})
    feat["site_opc"] = (
        df["primary_tumor_site"].astype(str).str.strip().str.lower() == "oropharynx"
    ).astype(float)
    feat["age_raw"] = pd.to_numeric(df["age_at_initial_diagnosis"], errors="coerce")

    # Z-score age on training data only
    train_age = feat.loc[feat.index.isin(train_ids), "age_raw"]
    age_mean = float(train_age.mean())
    age_std = float(train_age.std())
    feat["age_z"] = (feat["age_raw"] - age_mean) / age_std

    return feat[PARSIMONIOUS_FEATURES]


# ============================================================================
# Fine-Gray implementation via Geskus augmented dataset
# ============================================================================

def estimate_censoring_km(durations, events):
    """KM estimate of censoring survival G_c(t) = P(not censored before t)."""
    cens_indicator = (np.asarray(events) == 0).astype(int)
    kmf = KaplanMeierFitter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kmf.fit(np.asarray(durations), event_observed=cens_indicator, label="censoring")
    return kmf


def build_augmented_dataset(durations, events, X_df):
    """Build Fine-Gray augmented dataset (Geskus 2011).

    For competing-event patients, creates phantom rows at each subsequent
    cancer event time with IPCW weight G_c(T_i) / G_c(t_j).

    Parameters
    ----------
    durations : array, shape (n,)
    events : array, shape (n,)  0=censored, 1=cancer death, 2=competing event
    X_df : pd.DataFrame, shape (n, p), aligned with durations/events

    Returns
    -------
    aug_df : DataFrame with columns [start, stop, event_fg, weight_fg, *features]
    """
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    n = len(durations)
    feature_cols = list(X_df.columns)

    cancer_times = np.sort(np.unique(durations[events == 1]))
    kmf_cens = estimate_censoring_km(durations, events)

    def G_c(t):
        return max(float(kmf_cens.predict(max(float(t), 1e-6))), 1e-9)

    rows = []
    patient_ids = list(X_df.index) if hasattr(X_df, "index") else list(range(n))

    for i in range(n):
        base_row = dict(zip(feature_cols, X_df.iloc[i].values))
        t_i = durations[i]
        e_i = int(events[i])
        pid = patient_ids[i]

        if e_i in (0, 1):
            row = {"patient_id": pid, "start": 0.0, "stop": t_i,
                   "event_fg": int(e_i == 1), "weight_fg": 1.0}
            row.update(base_row)
            rows.append(row)

        else:  # competing event
            # Standard row up to competing event time
            row = {"patient_id": pid, "start": 0.0, "stop": t_i,
                   "event_fg": 0, "weight_fg": 1.0}
            row.update(base_row)
            rows.append(row)

            # Phantom rows at each subsequent cancer event time
            g_ti = G_c(t_i)
            future_t = cancer_times[cancer_times > t_i]
            prev_t = t_i
            for t_j in future_t:
                g_tj = G_c(t_j)
                w = g_ti / g_tj
                row = {"patient_id": pid, "start": prev_t, "stop": t_j,
                       "event_fg": 0, "weight_fg": float(w)}
                row.update(base_row)
                rows.append(row)
                prev_t = t_j

    return pd.DataFrame(rows)


def fit_fine_gray(durations, events, X_df, penalizer=COX_PENALIZER):
    """Fit Fine-Gray subdistribution hazard model via Geskus augmented dataset."""
    aug_df = build_augmented_dataset(durations, events, X_df)
    feature_cols = list(X_df.columns)
    fit_cols = ["patient_id", "start", "stop", "event_fg", "weight_fg"] + feature_cols

    import warnings as _warnings
    cph = CoxPHFitter(penalizer=penalizer)
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")  # suppress non-integer-weights noise; cluster_col → robust SE
        cph.fit(
            aug_df[fit_cols],
            duration_col="stop",
            event_col="event_fg",
            entry_col="start",
            weights_col="weight_fg",
            cluster_col="patient_id",   # cluster-robust SE: phantom rows clustered by original patient
            show_progress=False,
        )
    return cph, aug_df


def fit_cause_specific_cox(durations, events, X_df, penalizer=COX_PENALIZER):
    """Fit cause-specific CoxPH (competing events treated as censored)."""
    feature_cols = list(X_df.columns)
    df_fit = X_df.copy()
    df_fit["duration"] = np.asarray(durations, dtype=float)
    df_fit["event"] = (np.asarray(events) == 1).astype(int)
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(df_fit, duration_col="duration", event_col="event", show_progress=False)
    return cph


# ============================================================================
# Summary extraction
# ============================================================================

def extract_model_summary(cph, model_name, n_total, n_event1, n_event2, n_censored):
    """Extract HR/SHR with 95% CI and p-values from fitted CoxPHFitter."""
    summary = cph.summary
    rows = []
    for coef_name in summary.index:
        rows.append({
            "model": model_name,
            "covariate": coef_name,
            "coef": float(summary.loc[coef_name, "coef"]),
            "exp_coef": float(summary.loc[coef_name, "exp(coef)"]),
            "exp_coef_lower_95": float(summary.loc[coef_name, "exp(coef) lower 95%"]),
            "exp_coef_upper_95": float(summary.loc[coef_name, "exp(coef) upper 95%"]),
            "p": float(summary.loc[coef_name, "p"]),
            "n_total": n_total,
            "n_event1": n_event1,
            "n_event2": n_event2,
            "n_censored": n_censored,
        })
    return rows


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 78)
    print("Fine-Gray competing-risk check for cancer-specific survival")
    print("=" * 78)

    # ---- Load and encode data ----
    df, train_ids, test_ids = load_raw_data()
    outcome = encode_outcome(df)
    feat_pars = encode_parsimonious_features(df, train_ids)

    combined = outcome.join(feat_pars, how="inner")
    combined = combined.dropna(subset=PARSIMONIOUS_FEATURES)

    n_total_cc = len(combined)
    n_cancer = int((combined["event_cr"] == 1).sum())
    n_competing = int((combined["event_cr"] == 2).sum())
    n_censored_cc = int((combined["event_cr"] == 0).sum())

    print(f"\nPatients with complete values for the five covariates (n={n_total_cc}):")
    print(f"  Cancer deaths (event=1): {n_cancer}")
    print(f"  Competing events (event=2): {n_competing}")
    print(f"  Censored (event=0): {n_censored_cc}")

    durations = combined["duration_months"].values
    events_cr = combined["event_cr"].values
    X_pars = combined[PARSIMONIOUS_FEATURES]

    # ---- Cohort summary JSON ----
    cohort_summary = {
        "n_total_full_cohort": 763,
        "n_cancer_deaths_full_cohort": 115,
        "n_noncancer_deaths_full_cohort": 89,
        "n_unknown_deaths_full_cohort": 9,
        "n_alive_full_cohort": 550,
        "n_complete_case_parsimonious": n_total_cc,
        "n_cancer_deaths_cc": n_cancer,
        "n_competing_events_cc": n_competing,
        "n_censored_cc": n_censored_cc,
        "duration_median_months": float(np.median(durations)),
        "duration_q1_months": float(np.percentile(durations, 25)),
        "duration_q3_months": float(np.percentile(durations, 75)),
        "competing_event_fraction_pct": round(100.0 * n_competing / n_total_cc, 1),
        "note": (
            "Parsimonious model: age, T-stage binary, N-stage binary, sex, site. "
            "Patients with TX or NX excluded (complete case)."
        ),
    }
    (OUT_DIR / "cohort_competing_risk.json").write_text(json.dumps(cohort_summary, indent=2))
    print(f"\nWrote cohort_competing_risk.json")

    # ---- 1. Cause-specific Cox (parsimonious) ----
    print("\n[1] Cause-specific Cox — parsimonious 5-feature model (full cohort)...")
    cph_cs = fit_cause_specific_cox(durations, events_cr, X_pars)
    cox_rows = extract_model_summary(cph_cs, "cause_specific_cox",
                                     n_total_cc, n_cancer, n_competing, n_censored_cc)
    (OUT_DIR / "parsimonious_cox.json").write_text(json.dumps(cox_rows, indent=2))
    print(f"  Train concordance: {cph_cs.concordance_index_:.4f}")
    print("  HRs:")
    for r in cox_rows:
        print(f"    {r['covariate']:22s}  HR={r['exp_coef']:.3f}"
              f" [{r['exp_coef_lower_95']:.3f}–{r['exp_coef_upper_95']:.3f}]  p={r['p']:.3f}")

    # ---- 2. Fine-Gray (parsimonious) ----
    print("\n[2] Fine-Gray — parsimonious 5-feature model (full cohort)...")
    cph_fg, aug_df = fit_fine_gray(durations, events_cr, X_pars)
    fg_rows = extract_model_summary(cph_fg, "fine_gray",
                                    n_total_cc, n_cancer, n_competing, n_censored_cc)
    (OUT_DIR / "fine_gray_parsimonious.json").write_text(json.dumps(fg_rows, indent=2))
    n_aug = len(aug_df)
    print(f"  Augmented dataset: {n_aug} rows ({n_aug - n_total_cc} phantom)")
    (OUT_DIR / "fine_gray_rows.json").write_text(json.dumps({
        "n_patients": n_total_cc,
        "n_rows": n_aug,
        "n_added_rows": n_aug - n_total_cc,
        "n_patients_with_competing_event": n_competing,
    }, indent=2))
    print("  SHRs:")
    for r in fg_rows:
        print(f"    {r['covariate']:22s}  SHR={r['exp_coef']:.3f}"
              f" [{r['exp_coef_lower_95']:.3f}–{r['exp_coef_upper_95']:.3f}]  p={r['p']:.3f}")

    # ---- 3. Full-feature Cox on train/test split ----
    print("\n[3] Full-feature cause-specific Cox (seed=42, train/test split)...")
    cfg = load_config("css")
    train_ids_fs, _val_ids_fs, test_ids_fs = get_splits(
        cfg.paths.split_file,
        val_fraction=cfg.model.val_fraction,
        val_seed=42,
    )
    store = build_feature_store(
        cfg.paths,
        train_ids=list(train_ids_fs),
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True,
        use_tma_cell_density=False,
        competing_risk="censor",
        target_kind="os",
        use_wsi_lymphnode=False,
        use_wsi_primary_tumor=False,
        use_clinicopath=True,
        wsi_aggregation="mean",
        tma_only=False,
    )
    feat_df = store.clinicopathological_features
    tgt_df = store.targets

    kept_tr = [p for p in train_ids_fs if p in feat_df.index and p in tgt_df.index]
    kept_te = [p for p in test_ids_fs if p in feat_df.index and p in tgt_df.index]
    X_tr = feat_df.loc[kept_tr].values.astype(np.float32)
    y_tr = tgt_df.loc[kept_tr]
    X_te = feat_df.loc[kept_te].values.astype(np.float32)
    y_te = tgt_df.loc[kept_te]

    keep_mask = X_tr.var(axis=0) > 1e-8
    X_tr = X_tr[:, keep_mask]
    X_te = X_te[:, keep_mask]
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)
    cols = [f"f{i}" for i in range(X_tr_s.shape[1])]

    df_tr_full = pd.DataFrame(X_tr_s, columns=cols)
    df_tr_full["duration"] = y_tr["duration"].values
    df_tr_full["event"] = y_tr["event"].astype(int).values
    cph_full_cs = CoxPHFitter(penalizer=COX_PENALIZER)
    cph_full_cs.fit(df_tr_full, duration_col="duration", event_col="event", show_progress=False)

    risk_te_cs = cph_full_cs.predict_partial_hazard(
        pd.DataFrame(X_te_s, columns=cols)
    ).values
    cs_cindex = concordance_index(
        y_te["duration"].values, -risk_te_cs, y_te["event"].astype(int).values
    )
    print(f"  Cause-specific Cox test c-index: {cs_cindex:.4f}")

    # ---- 4. Full-feature Fine-Gray on train/test split ----
    print("\n[4] Full-feature Fine-Gray (seed=42, train/test split)...")
    raw_outcome = encode_outcome(df)
    event_cr_series = raw_outcome["event_cr"].reindex(feat_df.index).fillna(0).astype(int)
    dur_series = raw_outcome["duration_months"].reindex(feat_df.index)

    tr_durs = dur_series.loc[kept_tr].values
    tr_events_cr = event_cr_series.loc[kept_tr].values
    te_durs = dur_series.loc[kept_te].values
    te_events_cr = event_cr_series.loc[kept_te].values

    X_tr_df = pd.DataFrame(X_tr_s, columns=cols, index=kept_tr)
    X_te_df = pd.DataFrame(X_te_s, columns=cols, index=kept_te)

    cph_full_fg, _ = fit_fine_gray(
        pd.Series(tr_durs, index=kept_tr),
        tr_events_cr,
        X_tr_df,
    )
    risk_te_fg = cph_full_fg.predict_partial_hazard(X_te_df).values
    fg_cindex = concordance_index(
        te_durs, -risk_te_fg, (te_events_cr == 1).astype(int)
    )
    print(f"  Fine-Gray test c-index: {fg_cindex:.4f}")

    cindex_comparison = {
        "seed": 42,
        "n_train": len(kept_tr),
        "n_test": len(kept_te),
        "n_test_cancer_events": int((te_events_cr == 1).sum()),
        "n_test_competing_events": int((te_events_cr == 2).sum()),
        "cause_specific_cox_cindex": float(cs_cindex),
        "fine_gray_cindex": float(fg_cindex),
        "delta_fg_minus_cs": float(fg_cindex - cs_cindex),
        "note": "C-index evaluated using all test patients; event=1 for cancer death.",
    }
    (OUT_DIR / "full_feature_cindex.json").write_text(json.dumps(cindex_comparison, indent=2))
    print(f"  Wrote full_feature_cindex.json")

    # ---- 5. Aalen-Johansen CIF ----
    print("\n[5] Aalen-Johansen CIF (patients with complete values for the five covariates)...")
    from sksurv.nonparametric import cumulative_incidence_competing_risks

    t_uniq, cif = cumulative_incidence_competing_risks(
        events_cr.astype(int), durations.astype(float)
    )

    def cif_at(t_target, cif_arr):
        mask = t_uniq <= t_target
        return float(cif_arr[mask][-1]) if mask.any() else 0.0

    aj_summary = {
        "n_total": n_total_cc,
        "n_cancer_deaths": n_cancer,
        "n_competing_events": n_competing,
        "cif_cancer_at_12m": cif_at(12, cif[1]),
        "cif_cancer_at_24m": cif_at(24, cif[1]),
        "cif_cancer_at_60m": cif_at(60, cif[1]),
        "cif_competing_at_12m": cif_at(12, cif[2]),
        "cif_competing_at_24m": cif_at(24, cif[2]),
        "cif_competing_at_60m": cif_at(60, cif[2]),
    }
    (OUT_DIR / "aalen_johansen_cif.json").write_text(json.dumps(aj_summary, indent=2))
    print(f"  Cancer CIF at 60m: {aj_summary['cif_cancer_at_60m']:.3f}")
    print(f"  Competing CIF at 60m: {aj_summary['cif_competing_at_60m']:.3f}")


if __name__ == "__main__":
    main()
