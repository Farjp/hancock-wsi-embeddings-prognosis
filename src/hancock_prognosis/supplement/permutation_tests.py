"""Permutation test of the R^2 of the first analysis (cancer-specific survival).

For each added modality (lymph-node WSI and primary-tumor WSI in the 323
patients with both slide types, and blood biomarkers in all patients) and each
seed (42, 7, 123):
  1. Fit the Clin+Path model (Cox, penalty 1) on the training patients and
     compute its martingale residuals in the training and test patients.
  2. Standardize the modality's features and reduce them to 16 principal
     components, both fitted on the training patients.
  3. Observed R^2: fit a ridge regression (penalty 1) of the training residuals
     on the components, and score it in the test patients as
     1 - SS_res / SS_tot.
  4. Permutation loop (1,000 permutations): shuffle the rows of the training
     components only, refit the ridge regression, and compute R^2 in the test
     patients.
  5. One-sided p: the share of permuted R^2 values that are at least as large
     as the observed R^2.

The lymph-node and primary-tumor rows of Table S1 use all patients with each
slide; r2_all_patients computes them with the functions of this module.

Paper: Note S1, Table S1 (blood rows).
Needs: results/complementarity/complementarity.json (first analysis), for a
cross-check of the observed R^2.
Output: results/permutation_tests/permutation_tests.json and
        permutation_tests_full.json (with the 1,000 permuted R^2 of each row)
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from hancock_prognosis.data.preprocessing import build_feature_store  # noqa: E402
from hancock_prognosis.data.splits import get_splits, load_split_file  # noqa: E402
from hancock_prognosis.blood import (  # noqa: E402
    aggregate_nearest_day0,
    fit_pipeline,
    load_blood_long,
    transform as blood_transform,
)
from hancock_prognosis.paths import (  # noqa: E402
    DATA_DIR, RESULTS_DIR, both_slides_split_file, load_config, results_dir)

# ---------------------------------------------------------------- paths
BLOOD_PATH = DATA_DIR / "StructuredData" / "blood_data.json"
FULL_SPLIT = DATA_DIR / "DataSplits_DataDictionaries" / "dataset_split_in.json"
MATCHED_SPLIT = both_slides_split_file()  # the 323 patients with both slide types
COMPLEMENTARITY_RESULTS = RESULTS_DIR / "complementarity" / "complementarity.json"
OUT_DIR = results_dir("permutation_tests")

# ---------------------------------------------------------------- constants (must match complementarity.py)
SEEDS = [42, 7, 123]
PCA_K = 16
COX_PENALIZER_PLAIN = 1.0
B_PERM = 1000
PERM_BASE_SEED = 20260519    # fixed; combined with seed index for each run

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------- low-level helpers (the same as in complementarity.py)

def _filter_train_only(X: pd.DataFrame, var_threshold: float = 1e-8):
    keep = X.var(axis=0).values > var_threshold
    cols = [c for c, k in zip(X.columns, keep) if k]
    sc = StandardScaler().fit(X[cols].values)
    return cols, sc


def _to_cox_df(X_std: np.ndarray, y: pd.DataFrame, cols: list) -> pd.DataFrame:
    df = pd.DataFrame(X_std, columns=cols, index=y.index)
    df["duration"] = y["duration"].values
    df["event"]    = y["event"].astype(int).values
    return df


def _fit_cox(df_tr: pd.DataFrame, penalizer: float) -> CoxPHFitter:
    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph.fit(df_tr, duration_col="duration", event_col="event",
                show_progress=False, robust=False)
    return cph


def _cox_score(cph: CoxPHFitter, X_std: np.ndarray, cols: list,
               index: pd.Index) -> np.ndarray:
    df = pd.DataFrame(X_std, columns=cols, index=index)
    return np.asarray(cph.predict_log_partial_hazard(df).values).ravel()


def _martingale_residuals(cph: CoxPHFitter, X_std: np.ndarray,
                          cols: list, y: pd.DataFrame) -> np.ndarray:
    """M_i = delta_i - Lambda_hat(T_i | X_i).  Same as in complementarity.py."""
    df    = pd.DataFrame(X_std, columns=cols, index=y.index)
    durations = y["duration"].values.astype(float)
    events    = y["event"].astype(int).values
    times = sorted(set(durations.tolist()))
    ch    = cph.predict_cumulative_hazard(df, times=times)
    M     = np.zeros(len(y))
    for i, (pid, t) in enumerate(zip(y.index, durations)):
        col = pid if pid in ch.columns else ch.columns[i]
        if t in ch.index:
            lam = float(ch.loc[t, col])
        else:
            tt  = ch.index[ch.index <= t]
            lam = float(ch.loc[tt[-1], col]) if len(tt) else 0.0
        M[i] = events[i] - lam
    return M


def _pca_pair(X_tr: np.ndarray, X_te: np.ndarray, k: int = PCA_K):
    k_eff = min(k, X_tr.shape[1], X_tr.shape[0])
    pca   = PCA(n_components=k_eff, random_state=0).fit(X_tr)
    return pca.transform(X_tr), pca.transform(X_te), pca


def _r2_ridge(X_tr_pca: np.ndarray, M_tr: np.ndarray,
              X_te_pca: np.ndarray, M_te: np.ndarray) -> float:
    """Fit Ridge(alpha=1.0) on train; compute 1 - SS_res/SS_tot on test."""
    ridge   = Ridge(alpha=1.0).fit(X_tr_pca, M_tr)
    pred_te = ridge.predict(X_te_pca)
    ss_res  = float(np.sum((M_te - pred_te) ** 2))
    ss_tot  = float(np.sum((M_te - M_te.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


# ---------------------------------------------------------------- data design getters

def _wsi_design(modality: str, seed: int) -> dict:
    """Return clinical + WSI features for the 323 patients with both slide types, given seed."""
    cfg = load_config("css")
    train_ids, _v, test_ids = get_splits(
        str(MATCHED_SPLIT), val_fraction=cfg.model.val_fraction, val_seed=seed,
    )
    store = build_feature_store(
        cfg.paths, train_ids=list(train_ids),
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk,
        target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=(modality == "lymphnode"),
        use_wsi_primary_tumor=(modality == "primary_tumor"),
        use_clinicopath=True, wsi_aggregation="mean", tma_only=False,
    )
    wsi_df  = (store.wsi_lymphnode if modality == "lymphnode"
               else store.wsi_primary_tumor)
    clin_df = store.clinicopathological_features

    def _ids_in(ids):
        return [pid for pid in ids
                if pid in clin_df.index and pid in wsi_df.index
                and pid in store.targets.index]

    tr = _ids_in(train_ids)
    te = _ids_in(test_ids)
    return {
        "clinical_X_tr": clin_df.loc[tr], "clinical_X_te": clin_df.loc[te],
        "modality_X_tr": wsi_df.loc[tr],  "modality_X_te": wsi_df.loc[te],
        "y_tr": store.targets.loc[tr],     "y_te": store.targets.loc[te],
    }


def _blood_design(blood_wide: pd.DataFrame, cohort_ids: list, seed: int) -> dict:
    """Return clinical + Blood features for all patients, given seed."""
    cfg = load_config("css")
    train_ids, _v, test_ids = get_splits(
        str(FULL_SPLIT), val_fraction=cfg.model.val_fraction, val_seed=seed,
    )
    store = build_feature_store(
        cfg.paths, train_ids=list(train_ids),
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk,
        target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=False, use_wsi_primary_tumor=False,
        use_clinicopath=True, wsi_aggregation="mean", tma_only=False,
    )
    clin_df = store.clinicopathological_features
    targets = store.targets
    train_ids = [p for p in train_ids if p in clin_df.index and p in targets.index]
    test_ids  = [p for p in test_ids  if p in clin_df.index and p in targets.index]
    pipe  = fit_pipeline(blood_wide, train_ids=train_ids, cohort_ids=cohort_ids)
    b_tr  = blood_transform(blood_wide, train_ids, pipe).astype(np.float32)
    b_te  = blood_transform(blood_wide, test_ids,  pipe).astype(np.float32)
    return {
        "clinical_X_tr": clin_df.loc[train_ids], "clinical_X_te": clin_df.loc[test_ids],
        "modality_X_tr": b_tr.loc[train_ids],    "modality_X_te": b_te.loc[test_ids],
        "y_tr": targets.loc[train_ids],           "y_te": targets.loc[test_ids],
    }


# ---------------------------------------------------------------- core permutation function

def run_permutation_null(
    modality_name: str,
    design: dict,
    seed: int,
    b_perm: int = B_PERM,
) -> dict:
    """Run the permutation null for one (modality, seed) combination.

    Returns a dict with keys:
        seed, n_train, n_test, n_events,
        observed_r2, null_r2_list (length b_perm),
        p_value (fraction of null >= observed),
        perm_rng_seed
    """
    clin_tr = design["clinical_X_tr"]
    clin_te = design["clinical_X_te"]
    mod_tr  = design["modality_X_tr"]
    mod_te  = design["modality_X_te"]
    y_tr    = design["y_tr"]
    y_te    = design["y_te"]

    # --- clinical Cox on training fold ---
    c_cols, c_sc = _filter_train_only(clin_tr)
    Xc_tr  = c_sc.transform(clin_tr[c_cols].values)
    Xc_te  = c_sc.transform(clin_te[c_cols].values)
    df_c   = _to_cox_df(Xc_tr, y_tr, c_cols)
    cph    = _fit_cox(df_c, COX_PENALIZER_PLAIN)

    # --- martingale residuals on train (for fitting ridge) and test (for R²) ---
    M_tr = _martingale_residuals(cph, Xc_tr, c_cols, y_tr)
    M_te = _martingale_residuals(cph, Xc_te, c_cols, y_te)

    # --- modality features: standardize on train, then PCA-16 ---
    m_cols, m_sc   = _filter_train_only(mod_tr)
    Xm_tr_std = m_sc.transform(mod_tr[m_cols].values)
    Xm_te_std = m_sc.transform(mod_te[m_cols].values)
    Xm_tr_pca, Xm_te_pca, _ = _pca_pair(Xm_tr_std, Xm_te_std, k=PCA_K)

    # --- observed R² ---
    observed_r2 = _r2_ridge(Xm_tr_pca, M_tr, Xm_te_pca, M_te)

    # --- permutation loop ---
    # Each permutation shuffles ONLY the training modality features (rows).
    # The test features and martingale residuals are unchanged.
    _MODALITY_OFFSETS = {"LN WSI": 0, "Blood": 1, "PT WSI": 2}
    perm_seed = PERM_BASE_SEED + _MODALITY_OFFSETS.get(modality_name, 3) * 100_000 + SEEDS.index(seed) * 10_000
    rng       = np.random.default_rng(perm_seed)
    null_r2   = []
    n_tr      = len(Xm_tr_pca)
    for _ in range(b_perm):
        perm       = rng.permutation(n_tr)
        Xm_tr_shuf = Xm_tr_pca[perm]          # shuffle training rows; test unchanged
        null_r2.append(_r2_ridge(Xm_tr_shuf, M_tr, Xm_te_pca, M_te))

    null_arr  = np.array(null_r2)
    p_value   = float(np.mean(null_arr >= observed_r2))

    e_te = y_te["event"].astype(int).values
    return {
        "seed":          seed,
        "n_train":       len(y_tr),
        "n_test":        len(y_te),
        "n_events":      int(e_te.sum()),
        "observed_r2":   float(observed_r2),
        "null_r2_mean":  float(null_arr.mean()),
        "null_r2_std":   float(null_arr.std()),
        "null_r2_p95":   float(np.percentile(null_arr, 95)),
        "null_r2_list":  null_r2,
        "p_value":       p_value,
        "b_perm":        b_perm,
        "perm_rng_seed": perm_seed,
    }


# ---------------------------------------------------------------- main

def main():
    print("=" * 70)
    print("Permutation test of the martingale R² of the first analysis")
    print(f"B_PERM={B_PERM}  SEEDS={SEEDS}")
    print("=" * 70)

    # Load blood data once (reused across seeds)
    blood_long = load_blood_long(BLOOD_PATH)
    blood_wide = aggregate_nearest_day0(blood_long)
    splits_raw = load_split_file(str(FULL_SPLIT))
    full_cohort_ids = sorted({pid for ids in splits_raw.values() for pid in ids})

    all_results: dict[str, list] = {}

    # --- LN WSI ---
    print("\n--- LN WSI (323 patients with both slide types) ---")
    ln_results = []
    for seed in SEEDS:
        print(f"  seed={seed} ... ", end="", flush=True)
        d = _wsi_design("lymphnode", seed)
        r = run_permutation_null("LN WSI", d, seed)
        print(f"observed_r2={r['observed_r2']:.4f}  p={r['p_value']:.4f}")
        ln_results.append(r)
    all_results["LN WSI"] = ln_results

    # --- Blood ---
    print("\n--- Blood (all patients) ---")
    bl_results = []
    for seed in SEEDS:
        print(f"  seed={seed} ... ", end="", flush=True)
        d = _blood_design(blood_wide, full_cohort_ids, seed)
        r = run_permutation_null("Blood", d, seed)
        print(f"observed_r2={r['observed_r2']:.4f}  p={r['p_value']:.4f}")
        bl_results.append(r)
    all_results["Blood"] = bl_results

    # --- PT WSI ---
    print("\n--- PT WSI (323 patients with both slide types) ---")
    pt_results = []
    for seed in SEEDS:
        print(f"  seed={seed} ... ", end="", flush=True)
        d = _wsi_design("primary_tumor", seed)
        r = run_permutation_null("PT WSI", d, seed)
        print(f"observed_r2={r['observed_r2']:.4f}  p={r['p_value']:.4f}")
        pt_results.append(r)
    all_results["PT WSI"] = pt_results

    # --- Cross-check against the observed R² of the first analysis ---
    print("\n--- Cross-check vs the first analysis (complementarity.py) ---")
    ref = json.loads(COMPLEMENTARITY_RESULTS.read_text())
    tol = 1e-4
    for mod_name, res_list in [("LN WSI", ln_results), ("Blood", bl_results)]:
        for r in res_list:
            ref_val = next(
                s["martingale_r2"] for s in ref["test_C"][mod_name]["per_seed"]
                if s["seed"] == r["seed"]
            )
            diff = abs(r["observed_r2"] - ref_val)
            status = "OK" if diff < tol else f"MISMATCH (diff={diff:.6f})"
            print(f"  {mod_name} seed={r['seed']}: new={r['observed_r2']:.6f}  "
                  f"ref={ref_val:.6f}  {status}")

    # --- Save JSON (without null_r2_list to keep file small; save separately) ---
    compact = {
        mod: [
            {k: v for k, v in r.items() if k != "null_r2_list"}
            for r in res_list
        ]
        for mod, res_list in all_results.items()
    }
    full_json = {
        "experiment": "permutation_test_of_r2",
        "b_perm": B_PERM,
        "seeds": SEEDS,
        "pca_k": PCA_K,
        "ridge_alpha": 1.0,
        "cox_penalizer": COX_PENALIZER_PLAIN,
        "r2_gate_threshold": 0.05,
        "results": all_results,
    }
    compact_json = {
        "experiment": "permutation_test_of_r2",
        "b_perm": B_PERM,
        "seeds": SEEDS,
        "r2_gate_threshold": 0.05,
        "results": compact,
    }
    full_path = OUT_DIR / "permutation_tests_full.json"
    full_path.write_text(json.dumps(full_json, indent=2, default=str))
    out_json = OUT_DIR / "permutation_tests.json"
    out_json.write_text(json.dumps(compact_json, indent=2, default=str))
    print(f"\nWrote {out_json}")
    print(f"Wrote {full_path}")

    # --- Print summary table ---
    print("\n" + "=" * 70)
    print("PERMUTATION NULL SUMMARY")
    print("=" * 70)
    header = f"{'Modality':<12} {'Seed':>6} {'Obs R²':>10} {'Null mean':>10} {'Null p95':>10} {'p-value':>10} {'Sig':>5}"
    print(header)
    print("-" * 70)
    for mod_name, res_list in all_results.items():
        for r in res_list:
            sig = "*" if r["p_value"] < 0.05 else ""
            print(f"{mod_name:<12} {r['seed']:>6} {r['observed_r2']:>10.4f} "
                  f"{r['null_r2_mean']:>10.4f} {r['null_r2_p95']:>10.4f} "
                  f"{r['p_value']:>10.4f} {sig:>5}")

    # --- Final paths ---
    print("\n--- Output paths ---")
    print(f"JSON (compact):  {out_json}")
    print(f"JSON (full):     {full_path}")


if __name__ == "__main__":
    main()
