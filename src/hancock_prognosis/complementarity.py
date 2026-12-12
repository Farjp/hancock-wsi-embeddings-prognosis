"""First analysis of added prognostic value, with the standalone models and the
tumor-site subgroups (cancer-specific survival).

Paper: Notes S8, S11, S12, S13 and S16, Table S4 (first analysis), and the
concordance index of the Clin+Path model with its 95% CI in the main text.

  Test A  the Clin+Path model (penalized Cox, penalty 1) in the 152 test
          patients, with a bootstrap 95% CI per seed
  Test B  each added modality alone (lymph-node WSI and primary-tumor WSI in
          the 323 patients with both slide types; blood biomarkers in all
          patients): 16 principal components, penalty chosen by 5-fold
          cross-validation. A modality whose concordance index is above 0.60
          in all three seeds goes on to Test C.
  Test C  the first analysis: R^2 of the modality's components against the
          martingale residuals of the Clin+Path model, and Delta c between the
          model with the added modality and the Clin+Path model, with a paired
          event-stratified bootstrap 95% CI (500 resamples)
  Subgroups  Test A in oropharyngeal and non-oropharyngeal tumors

Preprocessing is fitted on the training patients only. Seeds 42, 7 and 123.
Output: results/complementarity/complementarity.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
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
    DATA_DIR, both_slides_split_file, load_config, results_dir)

BLOOD_PATH = DATA_DIR / "StructuredData" / "blood_data.json"
FULL_SPLIT = DATA_DIR / "DataSplits_DataDictionaries" / "dataset_split_in.json"
MATCHED_SPLIT = both_slides_split_file()
OUT_DIR = results_dir("complementarity")

SEEDS = [42, 7, 123]
PCA_K = 16
COX_PENALIZER_GRID = [0.1, 0.5, 1.0, 2.0, 5.0]
COX_PENALIZER_PLAIN = 1.0  # the Clin+Path model's fixed penalty
N_FOLDS_CV = 5
N_BOOTSTRAP = 500
BOOT_RNG_SEED = 20260505

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------- utilities

def _cidx(d, e, r):
    if np.std(r) < 1e-12:
        return 0.5
    return float(concordance_index(d, -r, e.astype(int)))


def _stratified_event_resample(events_arr, rng):
    ev = np.where(events_arr == 1)[0]
    cn = np.where(events_arr == 0)[0]
    be = rng.choice(ev, size=len(ev), replace=True)
    bc = rng.choice(cn, size=len(cn), replace=True)
    return np.concatenate([be, bc])


def _bootstrap_ci_c(d, e, r, B=N_BOOTSTRAP, rng=None):
    if rng is None:
        rng = np.random.default_rng(BOOT_RNG_SEED)
    point = _cidx(d, e, r)
    samples = []
    for _ in range(B):
        idx = _stratified_event_resample(e, rng)
        try:
            samples.append(_cidx(d[idx], e[idx], r[idx]))
        except Exception:
            continue
    samples = np.asarray(samples)
    return point, float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5)), samples


def _paired_bootstrap_delta(d, e, r_a, r_b, B=N_BOOTSTRAP, rng=None):
    """Paired bootstrap of (c_b − c_a) using same resample indices both sides."""
    if rng is None:
        rng = np.random.default_rng(BOOT_RNG_SEED + 1)
    point_a = _cidx(d, e, r_a)
    point_b = _cidx(d, e, r_b)
    deltas = []
    for _ in range(B):
        idx = _stratified_event_resample(e, rng)
        try:
            ca = _cidx(d[idx], e[idx], r_a[idx])
            cb = _cidx(d[idx], e[idx], r_b[idx])
            deltas.append(cb - ca)
        except Exception:
            continue
    deltas = np.asarray(deltas)
    return (point_a, point_b, point_b - point_a,
            float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)),
            deltas)


def _filter_train_only(X: pd.DataFrame, var_threshold=1e-8):
    keep = X.var(axis=0).values > var_threshold
    cols = [c for c, k in zip(X.columns, keep) if k]
    sc = StandardScaler().fit(X[cols].values)
    return cols, sc


def _to_cox_df(X_std, y, cols):
    df = pd.DataFrame(X_std, columns=cols, index=y.index)
    df["duration"] = y["duration"].values
    df["event"] = y["event"].astype(int).values
    return df


def _fit_cox(df_tr, penalizer, l1_ratio=0.0):
    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph.fit(df_tr, duration_col="duration", event_col="event",
                show_progress=False, robust=False)
    return cph


def _cox_score(cph, X_std, cols, index):
    df = pd.DataFrame(X_std, columns=cols, index=index)
    return np.asarray(cph.predict_log_partial_hazard(df).values).ravel()


def _cv_select_penalizer(X_tr_df: pd.DataFrame, y_tr: pd.DataFrame,
                         seed: int, l1_ratio=0.0) -> float:
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(y_tr))
    folds = np.array_split(perm, N_FOLDS_CV)
    scores = {p: [] for p in COX_PENALIZER_GRID}
    for hold in folds:
        train_pos = np.array([i for i in perm if i not in set(hold.tolist())])
        Xt = X_tr_df.iloc[train_pos]; yt = y_tr.iloc[train_pos]
        Xv = X_tr_df.iloc[hold]; yv = y_tr.iloc[hold]
        if yt["event"].sum() < 2 or yv["event"].sum() < 1:
            continue
        cols, sc = _filter_train_only(Xt)
        if not cols:
            continue
        Xts = sc.transform(Xt[cols].values); Xvs = sc.transform(Xv[cols].values)
        df_tr = _to_cox_df(Xts, yt, cols)
        for p in COX_PENALIZER_GRID:
            try:
                cph = _fit_cox(df_tr, p, l1_ratio=l1_ratio)
                rva = _cox_score(cph, Xvs, cols, yv.index)
                scores[p].append(_cidx(yv["duration"].values,
                                       yv["event"].values, rva))
            except Exception:
                pass
    valid = {p: np.mean(v) for p, v in scores.items() if v}
    if not valid:
        return 1.0
    return max(valid, key=valid.get)


def _martingale_residuals_test(cph: CoxPHFitter, X_te_std: np.ndarray,
                               cols: list, y_te: pd.DataFrame) -> np.ndarray:
    """M_i = δ_i − Λ̂(T_i | X_i) using the fitted Breslow baseline."""
    df_te = pd.DataFrame(X_te_std, columns=cols, index=y_te.index)
    durations = y_te["duration"].values.astype(float)
    events = y_te["event"].astype(int).values
    # predict_cumulative_hazard returns DataFrame indexed by event_time, columns=patients
    times = sorted(set(durations.tolist()))
    ch = cph.predict_cumulative_hazard(df_te, times=times)
    # ch.columns matches df_te.index in lifelines >=0.27; verify alignment by index
    M = np.zeros(len(y_te))
    for i, (pid, t) in enumerate(zip(y_te.index, durations)):
        col = pid if pid in ch.columns else ch.columns[i]
        # find row with index==t (times param above ensures exact match)
        if t in ch.index:
            lam = float(ch.loc[t, col])
        else:
            # fall back to last available time <= t
            tt = ch.index[ch.index <= t]
            lam = float(ch.loc[tt[-1], col]) if len(tt) else 0.0
        M[i] = events[i] - lam
    return M


# ---------------------------------------------------------------- design builders

def _build_clinical_store(train_ids):
    cfg = load_config("css")
    return build_feature_store(
        cfg.paths, train_ids=list(train_ids),
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk,
        target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=False, use_wsi_primary_tumor=False,
        use_clinicopath=True, wsi_aggregation="mean", tma_only=False,
    )


def _build_wsi_store(train_ids, modality):
    cfg = load_config("css")
    return build_feature_store(
        cfg.paths, train_ids=list(train_ids),
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk,
        target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=(modality == "lymphnode"),
        use_wsi_primary_tumor=(modality == "primary_tumor"),
        use_clinicopath=True,  # need clinical for targets
        wsi_aggregation="mean", tma_only=False,
    )


def _xy_clin(store, ids):
    df = store.clinicopathological_features
    kept = [pid for pid in ids if pid in df.index and pid in store.targets.index]
    return df.loc[kept].copy(), store.targets.loc[kept].copy()


def _xy_wsi(store, ids, modality):
    df = (store.wsi_lymphnode if modality == "lymphnode"
          else store.wsi_primary_tumor)
    kept = [pid for pid in ids
            if pid in df.index and pid in store.targets.index]
    return df.loc[kept].copy(), store.targets.loc[kept].copy()


# ---------------------------------------------------------------- TEST A

def test_a_clinical(label, split_file, restrict_ids=None):
    """Clinical-only Cox on a cohort, bootstrap CI per seed."""
    print("=" * 78)
    print(f"TEST A — Clinical-only Cox  ({label})")
    print("=" * 78)
    rng = np.random.default_rng(BOOT_RNG_SEED)
    per_seed = []
    for seed in SEEDS:
        cfg = load_config("css")
        train_ids, _val_ids, test_ids = get_splits(
            str(split_file), val_fraction=cfg.model.val_fraction, val_seed=seed,
        )
        if restrict_ids is not None:
            train_ids = [p for p in train_ids if p in restrict_ids]
            test_ids = [p for p in test_ids if p in restrict_ids]
            if not train_ids or not test_ids:
                continue
        store = _build_clinical_store(train_ids)
        X_tr, y_tr = _xy_clin(store, train_ids)
        X_te, y_te = _xy_clin(store, test_ids)
        cols, sc = _filter_train_only(X_tr)
        Xts = sc.transform(X_tr[cols].values); Xtes = sc.transform(X_te[cols].values)
        df_tr = _to_cox_df(Xts, y_tr, cols)
        cph = _fit_cox(df_tr, COX_PENALIZER_PLAIN, l1_ratio=0.0)
        r_te = _cox_score(cph, Xtes, cols, y_te.index)
        d_te = y_te["duration"].values.astype(float)
        e_te = y_te["event"].astype(int).values
        point, lo, hi, _ = _bootstrap_ci_c(d_te, e_te, r_te, rng=rng)
        per_seed.append({
            "seed": seed, "n_train": len(train_ids), "n_test": len(test_ids),
            "n_events": int(e_te.sum()), "c_index": point,
            "ci_lower": lo, "ci_upper": hi, "ci_width": hi - lo,
        })
        print(f"  seed={seed:>3}  n_train={len(train_ids)}  n_test={len(test_ids)}  "
              f"events={int(e_te.sum())}  c={point:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  "
              f"width={hi - lo:.4f}")
    if per_seed:
        mc = mean(r["c_index"] for r in per_seed)
        mw = mean(r["ci_width"] for r in per_seed)
        print(f"  Across seeds: mean c={mc:.4f}  mean CI width={mw:.4f}")
        return {"label": label, "per_seed": per_seed,
                "mean_c": mc, "mean_ci_width": mw}
    return {"label": label, "per_seed": [], "mean_c": None, "mean_ci_width": None}


# ---------------------------------------------------------------- TEST B

def _pca_pair(X_tr, X_te, k=PCA_K):
    k_eff = min(k, X_tr.shape[1], X_tr.shape[0])
    pca = PCA(n_components=k_eff, random_state=0).fit(X_tr)
    return pca.transform(X_tr), pca.transform(X_te), pca


def test_b_modality_standalone(modality_name, get_design_for_seed,
                               cohort_label):
    """get_design_for_seed(seed) -> (X_tr_raw, X_te_raw, y_tr, y_te) for that seed."""
    print("=" * 78)
    print(f"TEST B — {modality_name} standalone Cox + PCA-{PCA_K}  ({cohort_label})")
    print("=" * 78)
    rng = np.random.default_rng(BOOT_RNG_SEED + 100)
    per_seed = []
    for seed in SEEDS:
        try:
            X_tr_raw, X_te_raw, y_tr, y_te = get_design_for_seed(seed)
        except Exception as exc:
            print(f"  seed={seed}: build failed → {exc}")
            continue
        if X_tr_raw.shape[0] < 20 or X_te_raw.shape[0] < 5:
            print(f"  seed={seed}: cohort too small (n_tr={X_tr_raw.shape[0]}, n_te={X_te_raw.shape[0]})")
            continue
        Xtr_pca, Xte_pca, _ = _pca_pair(X_tr_raw.values, X_te_raw.values, k=PCA_K)
        pca_cols = [f"pc{i}" for i in range(Xtr_pca.shape[1])]
        Xtr_df = pd.DataFrame(Xtr_pca, columns=pca_cols, index=y_tr.index)
        best_p = _cv_select_penalizer(Xtr_df, y_tr, seed)
        cols, sc = _filter_train_only(Xtr_df)
        Xts = sc.transform(Xtr_df[cols].values)
        Xtes_df = pd.DataFrame(Xte_pca, columns=pca_cols, index=y_te.index)
        Xtes = sc.transform(Xtes_df[cols].values)
        df_tr = _to_cox_df(Xts, y_tr, cols)
        cph = _fit_cox(df_tr, best_p, l1_ratio=0.0)
        r_te = _cox_score(cph, Xtes, cols, y_te.index)
        d_te = y_te["duration"].values.astype(float)
        e_te = y_te["event"].astype(int).values
        point, lo, hi, _ = _bootstrap_ci_c(d_te, e_te, r_te, rng=rng)
        per_seed.append({
            "seed": seed, "n_train": X_tr_raw.shape[0], "n_test": X_te_raw.shape[0],
            "n_events": int(e_te.sum()), "best_penalizer": best_p,
            "c_index": point, "ci_lower": lo, "ci_upper": hi, "ci_width": hi - lo,
        })
        print(f"  seed={seed:>3}  n_train={X_tr_raw.shape[0]}  n_test={X_te_raw.shape[0]}  "
              f"events={int(e_te.sum())}  pen={best_p}  "
              f"c={point:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    if not per_seed:
        return {"modality": modality_name, "cohort": cohort_label, "per_seed": [],
                "passes_gate": False, "mean_c": None}
    cs = [r["c_index"] for r in per_seed]
    mc = mean(cs); mw = mean(r["ci_width"] for r in per_seed)
    passes = all(c > 0.60 for c in cs)
    print(f"  Across seeds: mean c={mc:.4f}  ({'PASS' if passes else 'FAIL'} gate c>0.60 across all 3)")
    return {"modality": modality_name, "cohort": cohort_label,
            "per_seed": per_seed, "mean_c": mc, "mean_ci_width": mw,
            "passes_gate": passes}


# ---------------------------------------------------------------- TEST C

def test_c_marginal(modality_name, get_designs_for_seed, cohort_label,
                    combined_clinical="pca", baseline_penalizer="fixed",
                    keep_scores=False):
    """Run C1 (martingale R²) and C2 (combined Δc + paired bootstrap).

    get_designs_for_seed(seed) -> dict with:
        clinical_X_tr, clinical_X_te (raw clin features for SAME cohort as modality)
        modality_X_tr, modality_X_te (raw modality features)
        y_tr, y_te

    Two design axes, both defaulting to the first analysis (Note S12), so that
    its outputs stay reproducible:

    combined_clinical : {"pca", "full"}
        How the clinical block enters the *augmented* model. ``"pca"`` compresses
        it to PCA-16 before concatenating the modality PCs — which makes Δc a
        contrast between an 85-covariate baseline and a 16+16 augmented model, so
        clinical information lost to the compression is charged against the
        modality. ``"full"`` keeps the clinical block uncompressed on both sides,
        making Δc a clean "baseline vs baseline + modality" nested contrast.
    baseline_penalizer : {"fixed", "cv"}
        ``"fixed"`` uses COX_PENALIZER_PLAIN for the baseline arm while the
        augmented arm is CV-tuned (asymmetric). ``"cv"`` selects the penalty on
        the same internal partition for both arms.
    keep_scores : bool
        If True, each per-seed record also holds the test ids, durations and
        events and both arms' test risk scores, so Δc can be re-read on any
        subset of test patients. Changes no computed value.
    """
    if combined_clinical not in ("pca", "full"):
        raise ValueError(f"combined_clinical must be 'pca' or 'full', got {combined_clinical!r}")
    if baseline_penalizer not in ("fixed", "cv"):
        raise ValueError(f"baseline_penalizer must be 'fixed' or 'cv', got {baseline_penalizer!r}")
    print("=" * 78)
    print(f"TEST C — Marginal contribution of {modality_name}  ({cohort_label})")
    print("=" * 78)
    rng_c = np.random.default_rng(BOOT_RNG_SEED + 200)
    per_seed = []
    for seed in SEEDS:
        d = get_designs_for_seed(seed)
        clin_tr, clin_te = d["clinical_X_tr"], d["clinical_X_te"]
        mod_tr, mod_te = d["modality_X_tr"], d["modality_X_te"]
        y_tr, y_te = d["y_tr"], d["y_te"]

        # ---- (1) Fit clinical-only Cox on this cohort -------------------------
        c_cols, c_sc = _filter_train_only(clin_tr)
        Xc_tr = c_sc.transform(clin_tr[c_cols].values)
        Xc_te = c_sc.transform(clin_te[c_cols].values)
        df_c_tr = _to_cox_df(Xc_tr, y_tr, c_cols)
        if baseline_penalizer == "cv":
            base_p = _cv_select_penalizer(
                pd.DataFrame(Xc_tr, columns=c_cols, index=y_tr.index), y_tr, seed)
        else:
            base_p = COX_PENALIZER_PLAIN
        cph_c = _fit_cox(df_c_tr, base_p, l1_ratio=0.0)
        r_c_te = _cox_score(cph_c, Xc_te, c_cols, y_te.index)

        # ---- (2) Modality PCA-16 features ------------------------------------
        # Standardize raw modality features on train fold first.
        m_cols, m_sc = _filter_train_only(mod_tr)
        Xm_tr_std = m_sc.transform(mod_tr[m_cols].values)
        Xm_te_std = m_sc.transform(mod_te[m_cols].values)
        Xm_tr_pca, Xm_te_pca, _ = _pca_pair(Xm_tr_std, Xm_te_std, k=PCA_K)

        # ---- (3) C1: martingale residuals R² ---------------------------------
        M_te = _martingale_residuals_test(cph_c, Xc_te, c_cols, y_te)
        # Also compute train residuals for fitting the ridge regressor.
        M_tr = _martingale_residuals_test(cph_c, Xc_tr, c_cols, y_tr)
        ridge = Ridge(alpha=1.0).fit(Xm_tr_pca, M_tr)
        # Test R² (1 − SS_res/SS_tot)
        pred_te = ridge.predict(Xm_te_pca)
        ss_res = float(np.sum((M_te - pred_te) ** 2))
        ss_tot = float(np.sum((M_te - M_te.mean()) ** 2))
        r2_te = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        # ---- (4) C2: combined Cox + paired bootstrap on Δc -------------------
        # Clinical block (PCA-16 or uncompressed) + modality PCA-16
        if combined_clinical == "pca":
            Xc_tr_blk, Xc_te_blk, _ = _pca_pair(Xc_tr, Xc_te, k=PCA_K)
            clin_names = [f"c{i}" for i in range(Xc_tr_blk.shape[1])]
        else:
            # Nested contrast: the augmented model contains the baseline design
            # verbatim, so Δc isolates the modality's increment.
            Xc_tr_blk, Xc_te_blk = Xc_tr, Xc_te
            clin_names = [f"c_{c}" for c in c_cols]
        Xcomb_tr = np.hstack([Xc_tr_blk, Xm_tr_pca])
        Xcomb_te = np.hstack([Xc_te_blk, Xm_te_pca])
        comb_cols = (clin_names
                     + [f"m{i}" for i in range(Xm_tr_pca.shape[1])])
        # CV penalizer for combined model
        Xcomb_tr_df = pd.DataFrame(Xcomb_tr, columns=comb_cols, index=y_tr.index)
        best_p = _cv_select_penalizer(Xcomb_tr_df, y_tr, seed)
        cb_cols, cb_sc = _filter_train_only(Xcomb_tr_df)
        Xcb_tr = cb_sc.transform(Xcomb_tr_df[cb_cols].values)
        Xcb_te_df = pd.DataFrame(Xcomb_te, columns=comb_cols, index=y_te.index)
        Xcb_te = cb_sc.transform(Xcb_te_df[cb_cols].values)
        df_cb_tr = _to_cox_df(Xcb_tr, y_tr, cb_cols)
        cph_cb = _fit_cox(df_cb_tr, best_p, l1_ratio=0.0)
        r_cb_te = _cox_score(cph_cb, Xcb_te, cb_cols, y_te.index)

        d_te = y_te["duration"].values.astype(float)
        e_te = y_te["event"].astype(int).values
        c_clin, c_comb, dc, lo, hi, _ = _paired_bootstrap_delta(
            d_te, e_te, r_c_te, r_cb_te, rng=rng_c,
        )

        # Verdict
        if (lo > 0.0 and r2_te > 0.05):
            verdict = "INDEPENDENT_SIGNAL"
        elif (lo <= 0.0 and r2_te <= 0.0):
            verdict = "REDUNDANT"
        elif (lo <= 0.0 and r2_te > 0.05):
            verdict = "UNDERPOWERED"
        else:
            verdict = "AMBIGUOUS"

        per_seed.append({
            "seed": seed, "n_test": len(d_te), "n_events": int(e_te.sum()),
            "c_clinical": c_clin, "c_combined": c_comb, "delta_c": dc,
            "delta_ci_lo": lo, "delta_ci_hi": hi,
            "martingale_r2": r2_te, "best_penalizer_combined": best_p,
            "penalizer_baseline": base_p, "n_dims_baseline": len(c_cols),
            "n_dims_combined": len(cb_cols), "verdict": verdict,
        })
        if keep_scores:
            per_seed[-1].update({
                "test_ids": [str(p) for p in y_te.index],
                "test_duration": d_te.tolist(), "test_event": e_te.tolist(),
                "risk_baseline_te": r_c_te.tolist(), "risk_augmented_te": r_cb_te.tolist(),
            })
        print(f"  seed={seed:>3}  c_clin={c_clin:.4f}  c_comb={c_comb:.4f}  "
              f"Δ={dc:+.4f}  CI[{lo:+.4f},{hi:+.4f}]  R²(martingale)={r2_te:+.4f}  "
              f"→ {verdict}")

    # Aggregate verdict across seeds
    if per_seed:
        verdicts = [r["verdict"] for r in per_seed]
        r2s = [r["martingale_r2"] for r in per_seed]
        dcs = [r["delta_c"] for r in per_seed]
        # Use mean Δc CI from seed point estimates' bootstrap CIs (per-seed) —
        # report range of (lo, hi) across seeds plus mean Δc.
        mean_dc = mean(dcs); mean_r2 = mean(r2s)
        agg_lo = min(r["delta_ci_lo"] for r in per_seed)
        agg_hi = max(r["delta_ci_hi"] for r in per_seed)
        # Aggregate label: choose by majority; tie-break toward UNDERPOWERED if any.
        from collections import Counter
        counts = Counter(verdicts)
        if "INDEPENDENT_SIGNAL" in counts and counts["INDEPENDENT_SIGNAL"] >= 2:
            agg = "INDEPENDENT_SIGNAL"
        elif "UNDERPOWERED" in counts and counts["UNDERPOWERED"] >= 1 and mean_r2 > 0.05:
            agg = "UNDERPOWERED"
        elif counts.get("REDUNDANT", 0) >= 2:
            agg = "REDUNDANT"
        else:
            agg = "AMBIGUOUS"
        # Per-seed CI behavior is a reportable quantity in its own right: the
        # envelope can span zero while individual seeds exclude it, and that
        # distinction is what separates "no seed showed a gain" from
        # "the seeds disagreed". Surface it rather than leaving it to be dug out.
        n_excl = sum(1 for r in per_seed if r["delta_ci_lo"] > 0.0)
        print(f"  Aggregate (n=3 seeds): mean Δc={mean_dc:+.4f}  "
              f"CI envelope [{agg_lo:+.4f}, {agg_hi:+.4f}]  "
              f"mean R²={mean_r2:+.4f}  "
              f"seeds with CI excluding 0: {n_excl}/{len(per_seed)}  → {agg}")
        return {"modality": modality_name, "cohort": cohort_label,
                "design": {"combined_clinical": combined_clinical,
                           "baseline_penalizer": baseline_penalizer},
                "per_seed": per_seed, "mean_delta_c": mean_dc,
                "ci_envelope_lo": agg_lo, "ci_envelope_hi": agg_hi,
                "mean_martingale_r2": mean_r2,
                "n_seeds_ci_excludes_zero": n_excl,
                "n_seeds_gate_pass": sum(
                    1 for r in per_seed if r["verdict"] == "INDEPENDENT_SIGNAL"),
                "aggregate_verdict": agg}
    return {"modality": modality_name, "cohort": cohort_label,
            "per_seed": [], "aggregate_verdict": "FAILED"}


# ---------------------------------------------------------------- design getters

def _wsi_design_getter(modality):
    def _get(seed):
        cfg = load_config("css")
        train_ids, _v, test_ids = get_splits(
            str(MATCHED_SPLIT), val_fraction=cfg.model.val_fraction, val_seed=seed,
        )
        store = _build_wsi_store(train_ids, modality)
        X_tr, y_tr = _xy_wsi(store, train_ids, modality)
        X_te, y_te = _xy_wsi(store, test_ids, modality)
        return X_tr, X_te, y_tr, y_te
    return _get


def _wsi_design_getter_full_c(modality):
    """Return clinical+modality designs jointly aligned (matched cohort)."""
    def _get(seed):
        cfg = load_config("css")
        train_ids, _v, test_ids = get_splits(
            str(MATCHED_SPLIT), val_fraction=cfg.model.val_fraction, val_seed=seed,
        )
        # Use a single feature_store call: clinical + WSI both on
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
        wsi_df = (store.wsi_lymphnode if modality == "lymphnode"
                  else store.wsi_primary_tumor)
        clin_df = store.clinicopathological_features
        # Intersect IDs: must have clinical, modality, and target
        def _ids_in(ids):
            return [pid for pid in ids
                    if pid in clin_df.index and pid in wsi_df.index
                    and pid in store.targets.index]
        tr = _ids_in(train_ids); te = _ids_in(test_ids)
        return {
            "clinical_X_tr": clin_df.loc[tr], "clinical_X_te": clin_df.loc[te],
            "modality_X_tr": wsi_df.loc[tr], "modality_X_te": wsi_df.loc[te],
            "y_tr": store.targets.loc[tr], "y_te": store.targets.loc[te],
        }
    return _get


def _blood_design_getter_b(blood_wide, cohort_ids):
    def _get(seed):
        cfg = load_config("css")
        train_ids, _v, test_ids = get_splits(
            str(FULL_SPLIT), val_fraction=cfg.model.val_fraction, val_seed=seed,
        )
        store = _build_clinical_store(train_ids)  # for targets
        targets = store.targets
        train_ids = [p for p in train_ids if p in targets.index]
        test_ids = [p for p in test_ids if p in targets.index]
        pipe = fit_pipeline(blood_wide, train_ids=train_ids, cohort_ids=cohort_ids)
        b_tr = blood_transform(blood_wide, train_ids, pipe).astype(np.float32)
        b_te = blood_transform(blood_wide, test_ids, pipe).astype(np.float32)
        return b_tr, b_te, targets.loc[train_ids], targets.loc[test_ids]
    return _get


def _blood_design_getter_c(blood_wide, cohort_ids):
    def _get(seed):
        cfg = load_config("css")
        train_ids, _v, test_ids = get_splits(
            str(FULL_SPLIT), val_fraction=cfg.model.val_fraction, val_seed=seed,
        )
        store = _build_clinical_store(train_ids)
        clin_df = store.clinicopathological_features
        targets = store.targets
        train_ids = [p for p in train_ids if p in clin_df.index and p in targets.index]
        test_ids = [p for p in test_ids if p in clin_df.index and p in targets.index]
        pipe = fit_pipeline(blood_wide, train_ids=train_ids, cohort_ids=cohort_ids)
        b_tr = blood_transform(blood_wide, train_ids, pipe).astype(np.float32)
        b_te = blood_transform(blood_wide, test_ids, pipe).astype(np.float32)
        return {
            "clinical_X_tr": clin_df.loc[train_ids],
            "clinical_X_te": clin_df.loc[test_ids],
            "modality_X_tr": b_tr.loc[train_ids],
            "modality_X_te": b_te.loc[test_ids],
            "y_tr": targets.loc[train_ids], "y_te": targets.loc[test_ids],
        }
    return _get


# ---------------------------------------------------------------- driver

def main():
    full_split_records = json.loads(FULL_SPLIT.read_text())
    matched_records = json.loads(MATCHED_SPLIT.read_text())

    # ---------------- TEST A on full cohort ----------------
    a_full = test_a_clinical(
        "Full in-distribution cohort (n=763)", FULL_SPLIT,
    )

    # ---------------- TEST B ----------------
    print()
    b1 = test_b_modality_standalone(
        "LN WSI", _wsi_design_getter("lymphnode"),
        "Matched pathology cohort (n=323)",
    )
    print()
    b2 = test_b_modality_standalone(
        "PT WSI", _wsi_design_getter("primary_tumor"),
        "Matched pathology cohort (n=323)",
    )
    print()

    # Blood needs cohort_ids
    splits_raw = load_split_file(str(FULL_SPLIT))
    full_cohort_ids = sorted({pid for ids in splits_raw.values() for pid in ids})
    blood_long = load_blood_long(BLOOD_PATH)
    blood_wide = aggregate_nearest_day0(blood_long)

    b3 = test_b_modality_standalone(
        "Blood", _blood_design_getter_b(blood_wide, full_cohort_ids),
        "Full in-distribution cohort (n=763)",
    )

    # ---------------- TEST C — only for modalities passing gate ----------------
    print()
    c_results = {}
    if b1["passes_gate"]:
        c_results["LN WSI"] = test_c_marginal(
            "LN WSI", _wsi_design_getter_full_c("lymphnode"),
            "Matched pathology cohort (n=323)",
        )
    else:
        c_results["LN WSI"] = {"skipped": True, "reason": "B gate failed (c≤0.60 in some seed)"}
        print("  LN WSI failed Test B gate — skipping Test C as instructed.")

    if b2["passes_gate"]:
        c_results["PT WSI"] = test_c_marginal(
            "PT WSI", _wsi_design_getter_full_c("primary_tumor"),
            "Matched pathology cohort (n=323)",
        )
    else:
        c_results["PT WSI"] = {"skipped": True, "reason": "B gate failed (c≤0.60 in some seed)"}
        print("  PT WSI failed Test B gate — skipping Test C as instructed.")

    if b3["passes_gate"]:
        c_results["Blood"] = test_c_marginal(
            "Blood", _blood_design_getter_c(blood_wide, full_cohort_ids),
            "Full in-distribution cohort (n=763)",
        )
    else:
        c_results["Blood"] = {"skipped": True, "reason": "B gate failed (c≤0.60 in some seed)"}
        print("  Blood failed Test B gate — skipping Test C as instructed.")

    # ---------------- Oropharynx subgroup ----------------
    print()
    # primary_tumor_site lives in pathological_data.json (not clinical)
    path = json.load(open(DATA_DIR / "StructuredData" / "pathological_data.json"))
    site_map = {str(r["patient_id"]): r.get("primary_tumor_site", "") for r in path}
    oroph_ids = {pid for pid, s in site_map.items() if s == "Oropharynx"}
    nonoroph_ids = {pid for pid, s in site_map.items() if s and s != "Oropharynx"}

    a_oroph = test_a_clinical(
        "Oropharyngeal subgroup (full cohort, site=Oropharynx)",
        FULL_SPLIT, restrict_ids=oroph_ids,
    )
    a_nonoroph = test_a_clinical(
        "Non-oropharyngeal subgroup (full cohort, site≠Oropharynx)",
        FULL_SPLIT, restrict_ids=nonoroph_ids,
    )

    # ---------------- Verdict block ----------------
    def _label(b_res, c_res):
        if not b_res["passes_gate"]:
            return "REDUNDANT (failed standalone gate; martingale not run)"
        return c_res.get("aggregate_verdict", "AMBIGUOUS")

    final = {
        "test_A_full_cohort": a_full,
        "test_B": {"LN WSI": b1, "PT WSI": b2, "Blood": b3},
        "test_C": c_results,
        "oropharynx_subgroup": {"oroph": a_oroph, "non_oroph": a_nonoroph},
    }
    out_json = OUT_DIR / "complementarity.json"
    out_json.write_text(json.dumps(final, indent=2, default=str))
    print(f"\nWrote {out_json}")

    # Verdict summary
    print("\n" + "=" * 78)
    print("VERDICT SUMMARY")
    print("=" * 78)
    for mod, b_res in [("LN WSI", b1), ("PT WSI", b2), ("Blood", b3)]:
        c_res = c_results[mod]
        label = _label(b_res, c_res)
        b_cs = ", ".join(f"{r['c_index']:.4f}" for r in b_res["per_seed"])
        if c_res.get("skipped"):
            extra = "(no Test C — failed standalone gate)"
        else:
            extra = (f"R²={c_res.get('mean_martingale_r2', float('nan')):+.4f}  "
                     f"Δc CI envelope=[{c_res.get('ci_envelope_lo', float('nan')):+.4f},"
                     f"{c_res.get('ci_envelope_hi', float('nan')):+.4f}]")
        print(f"  {mod:<10} → [{label}]  standalone-c per seed: [{b_cs}]  {extra}")


if __name__ == "__main__":
    main()
