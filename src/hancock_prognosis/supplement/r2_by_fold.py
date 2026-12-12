"""R^2 of the first analysis in training, validation and test patients
(cancer-specific survival).

For each added modality (lymph-node WSI and primary-tumor WSI in the 323
patients with both slide types, and blood biomarkers in all patients) and each
seed (42, 7, 123):
  1. Fit the Clin+Path model (Cox, penalty 1) on the training patients and
     compute its martingale residuals in the training, validation and test
     patients.
  2. Standardize the modality's features and reduce them to 16 principal
     components, both fitted on the training patients.
  3. Fit a ridge regression (penalty 1) of the training residuals on the
     components.
  4. R^2 = 1 - SS_res / SS_tot, separately in the training patients (the
     patients used for fitting), the validation patients and the test patients.
     The test R^2 equals the observed R^2 of permutation_tests.

The lymph-node and primary-tumor rows of Table S2 use all patients with each
slide; r2_all_patients computes them with the functions of this module.

Paper: Note S2, Table S2 (blood rows).
Output: results/r2_by_fold/r2_by_fold.json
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

BLOOD_PATH = DATA_DIR / "StructuredData" / "blood_data.json"
FULL_SPLIT = DATA_DIR / "DataSplits_DataDictionaries" / "dataset_split_in.json"
MATCHED_SPLIT = both_slides_split_file()  # the 323 patients with both slide types
OUT_DIR = results_dir("r2_by_fold")

SEEDS            = [42, 7, 123]
PCA_K            = 16
COX_PENALIZER    = 1.0
RIDGE_ALPHA      = 1.0
R2_GATE_THRESH   = 0.05

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------- helpers (the same as in permutation_tests.py)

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


def _martingale_residuals(cph: CoxPHFitter, X_std: np.ndarray,
                           cols: list, y: pd.DataFrame) -> np.ndarray:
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


def _pca_pair_three(X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray, k: int = PCA_K):
    k_eff = min(k, X_tr.shape[1], X_tr.shape[0])
    pca   = PCA(n_components=k_eff, random_state=0).fit(X_tr)
    return pca.transform(X_tr), pca.transform(X_va), pca.transform(X_te), pca


def _r2(pred: np.ndarray, true: np.ndarray) -> float:
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


# ---------------------------------------------------------------- design getters

def _wsi_design(modality: str, seed: int) -> dict:
    cfg = load_config("css")
    train_ids, val_ids, test_ids = get_splits(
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
    va = _ids_in(val_ids)
    te = _ids_in(test_ids)
    return {
        "clinical_X_tr": clin_df.loc[tr], "clinical_X_va": clin_df.loc[va],
        "clinical_X_te": clin_df.loc[te],
        "modality_X_tr": wsi_df.loc[tr],  "modality_X_va": wsi_df.loc[va],
        "modality_X_te": wsi_df.loc[te],
        "y_tr": store.targets.loc[tr], "y_va": store.targets.loc[va],
        "y_te": store.targets.loc[te],
        "val_ids": val_ids,
    }


def _blood_design(blood_wide: pd.DataFrame, cohort_ids: list, seed: int) -> dict:
    cfg = load_config("css")
    train_ids, val_ids, test_ids = get_splits(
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
    tr = [p for p in train_ids if p in clin_df.index and p in targets.index]
    va = [p for p in val_ids  if p in clin_df.index and p in targets.index]
    te = [p for p in test_ids if p in clin_df.index and p in targets.index]
    pipe  = fit_pipeline(blood_wide, train_ids=tr, cohort_ids=cohort_ids)
    b_tr  = blood_transform(blood_wide, tr, pipe).astype(np.float32)
    b_va  = blood_transform(blood_wide, va, pipe).astype(np.float32)
    b_te  = blood_transform(blood_wide, te, pipe).astype(np.float32)
    return {
        "clinical_X_tr": clin_df.loc[tr], "clinical_X_va": clin_df.loc[va],
        "clinical_X_te": clin_df.loc[te],
        "modality_X_tr": b_tr.loc[tr], "modality_X_va": b_va.loc[va],
        "modality_X_te": b_te.loc[te],
        "y_tr": targets.loc[tr], "y_va": targets.loc[va], "y_te": targets.loc[te],
        "val_ids": val_ids,
    }


# ---------------------------------------------------------------- core computation

def compute_fold_gate(modality_name: str, design: dict, seed: int) -> dict:
    """Compute martingale R² on train, val, and test folds.

    Steps:
      1. Fit clinical Cox on training fold.
      2. Compute martingale residuals on all three folds.
      3. Fit PCA-16 on training modality features.
      4. Fit Ridge(alpha=1.0) on (Xm_tr_pca, M_tr).
      5. Evaluate R² on each fold using the fitted Ridge.
    """
    clin_tr = design["clinical_X_tr"]
    clin_va = design["clinical_X_va"]
    clin_te = design["clinical_X_te"]
    mod_tr  = design["modality_X_tr"]
    mod_va  = design["modality_X_va"]
    mod_te  = design["modality_X_te"]
    y_tr    = design["y_tr"]
    y_va    = design["y_va"]
    y_te    = design["y_te"]

    # Step 1: clinical Cox on training fold
    c_cols, c_sc = _filter_train_only(clin_tr)
    Xc_tr = c_sc.transform(clin_tr[c_cols].values)
    Xc_va = c_sc.transform(clin_va[c_cols].values)
    Xc_te = c_sc.transform(clin_te[c_cols].values)
    df_c  = _to_cox_df(Xc_tr, y_tr, c_cols)
    cph   = _fit_cox(df_c, COX_PENALIZER)

    # Step 2: martingale residuals on all three folds
    M_tr = _martingale_residuals(cph, Xc_tr, c_cols, y_tr)
    M_va = _martingale_residuals(cph, Xc_va, c_cols, y_va)
    M_te = _martingale_residuals(cph, Xc_te, c_cols, y_te)

    # Step 3: modality features — standardize on training, PCA-16 on training
    m_cols, m_sc  = _filter_train_only(mod_tr)
    Xm_tr_std = m_sc.transform(mod_tr[m_cols].values)
    Xm_va_std = m_sc.transform(mod_va[m_cols].values)
    Xm_te_std = m_sc.transform(mod_te[m_cols].values)
    Xm_tr_pca, Xm_va_pca, Xm_te_pca, _pca = _pca_pair_three(
        Xm_tr_std, Xm_va_std, Xm_te_std, k=PCA_K
    )

    # Step 4: Ridge fitted on training fold
    ridge = Ridge(alpha=RIDGE_ALPHA).fit(Xm_tr_pca, M_tr)

    # Step 5: R² per fold
    r2_train = _r2(ridge.predict(Xm_tr_pca), M_tr)  # in-sample
    r2_val   = _r2(ridge.predict(Xm_va_pca), M_va)  # out-of-sample val
    r2_test  = _r2(ridge.predict(Xm_te_pca), M_te)  # out-of-sample test

    e_tr = y_tr["event"].astype(int).values
    e_va = y_va["event"].astype(int).values
    e_te = y_te["event"].astype(int).values

    overfit_ratio = (
        (r2_train - r2_val) / abs(r2_train)
        if r2_train != 0 and not np.isnan(r2_train) else float("nan")
    )

    return {
        "seed":          seed,
        "n_train":       len(y_tr),
        "n_val":         len(y_va),
        "n_test":        len(y_te),
        "n_events_tr":   int(e_tr.sum()),
        "n_events_va":   int(e_va.sum()),
        "n_events_te":   int(e_te.sum()),
        "r2_train":      float(r2_train),
        "r2_val":        float(r2_val),
        "r2_test":       float(r2_test),
        "overfit_ratio": float(overfit_ratio),
        "gate_pass_train": bool(r2_train >= R2_GATE_THRESH),
        "gate_pass_val":   bool(r2_val   >= R2_GATE_THRESH),
        "gate_pass_test":  bool(r2_test  >= R2_GATE_THRESH),
    }


# ---------------------------------------------------------------- main

def main():
    print("=" * 72)
    print("R² of the first analysis in training, validation and test patients")
    print(f"SEEDS={SEEDS}  PCA_K={PCA_K}  COX_PENALIZER={COX_PENALIZER}")
    print(f"R2_GATE_THRESH={R2_GATE_THRESH}")
    print("=" * 72)

    # Load blood data once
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
        r = compute_fold_gate("LN WSI", d, seed)
        print(f"R²_train={r['r2_train']:+.4f}  R²_val={r['r2_val']:+.4f}  "
              f"R²_test={r['r2_test']:+.4f}  overfit_ratio={r['overfit_ratio']:+.3f}")
        ln_results.append(r)
    all_results["LN WSI"] = ln_results

    # --- Blood ---
    print("\n--- Blood (all patients) ---")
    bl_results = []
    for seed in SEEDS:
        print(f"  seed={seed} ... ", end="", flush=True)
        d = _blood_design(blood_wide, full_cohort_ids, seed)
        r = compute_fold_gate("Blood", d, seed)
        print(f"R²_train={r['r2_train']:+.4f}  R²_val={r['r2_val']:+.4f}  "
              f"R²_test={r['r2_test']:+.4f}  overfit_ratio={r['overfit_ratio']:+.3f}")
        bl_results.append(r)
    all_results["Blood"] = bl_results

    # --- PT WSI ---
    print("\n--- PT WSI (323 patients with both slide types) ---")
    pt_results = []
    for seed in SEEDS:
        print(f"  seed={seed} ... ", end="", flush=True)
        d = _wsi_design("primary_tumor", seed)
        r = compute_fold_gate("PT WSI", d, seed)
        print(f"R²_train={r['r2_train']:+.4f}  R²_val={r['r2_val']:+.4f}  "
              f"R²_test={r['r2_test']:+.4f}  overfit_ratio={r['overfit_ratio']:+.3f}")
        pt_results.append(r)
    all_results["PT WSI"] = pt_results

    # ---- Cross-check test R² against permutation_tests.py ----
    ref_path = RESULTS_DIR / "permutation_tests" / "permutation_tests.json"
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        print("\n--- Cross-check test R² vs permutation_tests.py ---")
        for mod_name, res_list in [("LN WSI", ln_results), ("Blood", bl_results), ("PT WSI", pt_results)]:
            if mod_name not in ref.get("results", {}):
                continue
            for r in res_list:
                ref_r2 = next(
                    (s["observed_r2"] for s in ref["results"][mod_name]
                     if s["seed"] == r["seed"]), None
                )
                if ref_r2 is None:
                    continue
                diff = abs(r["r2_test"] - ref_r2)
                status = "OK" if diff < 1e-4 else f"MISMATCH (diff={diff:.6f})"
                print(f"  {mod_name} seed={r['seed']}: new_test_r2={r['r2_test']:.6f}  "
                      f"ref={ref_r2:.6f}  {status}")

    # ---- Aggregate summary table ----
    print("\n" + "=" * 72)
    print("R² BY FOLD: SUMMARY")
    print("=" * 72)
    hdr = (f"{'Modality':<10} {'Seed':>6} "
           f"{'R²_train':>10} {'R²_val':>10} {'R²_test':>10} "
           f"{'Overfit':>9} {'Stable?':>8}")
    print(hdr)
    print("-" * 72)
    for mod_name, res_list in all_results.items():
        for r in res_list:
            stable = (abs(r["r2_val"] - r["r2_test"]) < 0.02)
            print(f"{mod_name:<10} {r['seed']:>6} "
                  f"{r['r2_train']:>10.4f} {r['r2_val']:>10.4f} {r['r2_test']:>10.4f} "
                  f"{r['overfit_ratio']:>9.3f} {'yes' if stable else 'no':>8}")

    # ---- Summary stats per modality ----
    summary_stats = {}
    for mod_name, res_list in all_results.items():
        tr_vals  = [r["r2_train"] for r in res_list]
        va_vals  = [r["r2_val"]   for r in res_list]
        te_vals  = [r["r2_test"]  for r in res_list]
        ov_vals  = [r["overfit_ratio"] for r in res_list]
        summary_stats[mod_name] = {
            "mean_r2_train":  float(np.mean(tr_vals)),
            "mean_r2_val":    float(np.mean(va_vals)),
            "mean_r2_test":   float(np.mean(te_vals)),
            "std_r2_train":   float(np.std(tr_vals)),
            "std_r2_val":     float(np.std(va_vals)),
            "std_r2_test":    float(np.std(te_vals)),
            "mean_overfit_ratio": float(np.mean([v for v in ov_vals if not np.isnan(v)])),
            "gate_pass_val_all_seeds": all(r["gate_pass_val"] for r in res_list),
            "gate_pass_test_all_seeds": all(r["gate_pass_test"] for r in res_list),
            "val_test_diff_max": float(np.max(np.abs(np.array(va_vals) - np.array(te_vals)))),
            "stability_diagnosis": (
                "STABLE" if float(np.max(np.abs(np.array(va_vals) - np.array(te_vals)))) < 0.03
                else "VARIABLE"
            ),
        }
        print(f"\n  {mod_name}: mean R²_train={summary_stats[mod_name]['mean_r2_train']:+.4f}  "
              f"mean R²_val={summary_stats[mod_name]['mean_r2_val']:+.4f}  "
              f"mean R²_test={summary_stats[mod_name]['mean_r2_test']:+.4f}  "
              f"stability={summary_stats[mod_name]['stability_diagnosis']}")

    # ---- Save JSON ----
    out_json = OUT_DIR / "r2_by_fold.json"
    result_doc = {
        "experiment":      "r2_by_fold",
        "seeds":           SEEDS,
        "pca_k":           PCA_K,
        "cox_penalizer":   COX_PENALIZER,
        "ridge_alpha":     RIDGE_ALPHA,
        "r2_gate_threshold": R2_GATE_THRESH,
        "gate_definition": (
            "Ridge(alpha=1.0) fitted on (Xm_tr_pca, M_tr); "
            "R² = 1 - SS_res/SS_tot evaluated per fold. "
            "Training R² is in-sample. Validation and test R² are out-of-sample."
        ),
        "modalities": {
            "LN WSI":  {"cohort": "matched (n=323)", "split": "MATCHED_SPLIT"},
            "Blood":   {"cohort": "full (n=763)",    "split": "FULL_SPLIT"},
            "PT WSI":  {"cohort": "matched (n=323)", "split": "MATCHED_SPLIT"},
        },
        "results": {
            mod: res_list for mod, res_list in all_results.items()
        },
        "summary": summary_stats,
    }
    out_json.write_text(json.dumps(result_doc, indent=2, default=str))
    print(f"\nWrote: {out_json}")

    return result_doc


if __name__ == "__main__":
    main()
