"""Integrated Brier score and median follow-up for the Clin+Path model, recurrence.

Paper: Supplementary Note S10 (integrated Brier score 0.147, per seed 0.145 to
0.149, with 95% CIs spanning 0.124 to 0.169) and Note S15 (reverse
Kaplan-Meier median follow-up of 47.9 months for recurrence).

A penalized Cox model (lifelines, penalizer 1.0) is fitted on the training
patients of each seed (42, 7, 123) with every encoded clinical and
pathology-report feature and the recurrence endpoint. Its predicted survival
curves for the test patients are scored with the integrated Brier score
(inverse-probability-of-censoring weighting, scikit-survival), with a 95% CI
from 500 event-stratified bootstrap resamples of the test patients. The
reverse Kaplan-Meier median follow-up is computed on all patients with the
recurrence endpoint.
Output: results/recurrence_calibration/recurrence_calibration.json
"""
from __future__ import annotations

import json
from statistics import mean

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler

from hancock_prognosis.data.splits import get_splits  # noqa: E402
from hancock_prognosis.data.preprocessing import build_feature_store  # noqa: E402
from hancock_prognosis.survival_metrics import integrated_brier_score  # noqa: E402
from hancock_prognosis.paths import SEEDS, load_config, results_dir  # noqa: E402

OUT = results_dir("recurrence_calibration")
N_BOOTSTRAP = 500
COX_PENALIZER = 1.0
BOOT_RNG_SEED = 20260505


def _build_store(fit_ids):
    cfg = load_config("recurrence")
    return build_feature_store(
        cfg.paths, train_ids=list(fit_ids), n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk, target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=False, use_wsi_primary_tumor=False,
        use_clinicopath=True, wsi_aggregation="mean", tma_only=False,
    )


def _fit_and_survival(seed):
    cfg = load_config("recurrence")
    train_ids, _v, test_ids = get_splits(cfg.paths.split_file,
                                         val_fraction=cfg.model.val_fraction, val_seed=seed)
    store = _build_store(train_ids)
    cdf = store.clinicopathological_features
    tr = [p for p in train_ids if p in cdf.index and p in store.targets.index]
    te = [p for p in test_ids if p in cdf.index and p in store.targets.index]
    X_tr, X_te = cdf.loc[tr].values.astype(np.float32), cdf.loc[te].values.astype(np.float32)
    y_tr, y_te = store.targets.loc[tr], store.targets.loc[te]

    var = X_tr.var(axis=0)
    keep = var > 1e-8
    X_tr, X_te = X_tr[:, keep], X_te[:, keep]
    sc = StandardScaler().fit(X_tr)
    Xt, Xv = sc.transform(X_tr), sc.transform(X_te)
    cols = [f"f{i}" for i in range(Xt.shape[1])]
    df_tr = pd.DataFrame(Xt, columns=cols)
    df_tr["duration"] = y_tr["duration"].values
    df_tr["event"] = y_tr["event"].astype(int).values
    cph = CoxPHFitter(penalizer=COX_PENALIZER)
    cph.fit(df_tr, duration_col="duration", event_col="event", show_progress=False)

    bin_edges = np.asarray(store.bin_edges, dtype=float)
    midpoints = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    surv = cph.predict_survival_function(pd.DataFrame(Xv, columns=cols), times=midpoints)
    survival_probs = surv.values.T  # (N_test, n_bins)

    d = y_te["duration"].values.astype(float)
    e = y_te["event"].astype(int).values
    risk = cph.predict_partial_hazard(pd.DataFrame(Xv, columns=cols)).values
    return d, e, risk, survival_probs, bin_edges


def _strat_resample(e, rng):
    ev, cn = np.where(e == 1)[0], np.where(e == 0)[0]
    return np.concatenate([rng.choice(ev, len(ev), replace=True),
                           rng.choice(cn, len(cn), replace=True)])


def main():
    print("=" * 78)
    print("Integrated Brier score and median follow-up, Clin+Path model, recurrence")
    print("=" * 78)
    rng = np.random.default_rng(BOOT_RNG_SEED)
    per_seed = []
    for seed in SEEDS:
        d, e, risk, sp, edges = _fit_and_survival(seed)
        c = float(concordance_index(d, -risk, e))
        ibs = integrated_brier_score(e, d, sp, edges)
        boot = []
        for _ in range(N_BOOTSTRAP):
            idx = _strat_resample(e, rng)
            try:
                v = integrated_brier_score(e[idx], d[idx], sp[idx], edges)
                if not np.isnan(v):
                    boot.append(v)
            except Exception:
                continue
        boot = np.asarray(boot)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        per_seed.append({"seed": seed, "n_test": int(len(d)), "n_events": int(e.sum()),
                         "c_index": c, "ibs": float(ibs),
                         "ibs_ci_lower": lo, "ibs_ci_upper": hi})
        print(f"  seed={seed:>3}  n_test={len(d)}  events={int(e.sum())}  "
              f"c={c:.4f}  IBS={ibs:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    mean_ibs = mean(s["ibs"] for s in per_seed)
    ibs_vals = [s["ibs"] for s in per_seed]
    c_vals = [s["c_index"] for s in per_seed]
    print(f"\n  IBS across seeds: mean={mean_ibs:.4f}  range [{min(ibs_vals):.4f}, {max(ibs_vals):.4f}]")

    # ---- Reverse-KM median potential follow-up (recurrence endpoint, all patients) ----
    cfg = load_config("recurrence")
    all_ids, _v, _te = get_splits(cfg.paths.split_file, val_fraction=cfg.model.val_fraction, val_seed=42)
    store = _build_store(all_ids)
    tgt = store.targets
    dur = tgt["duration"].values.astype(float)
    ev = tgt["event"].astype(int).values
    kmf = KaplanMeierFitter()
    kmf.fit(dur, event_observed=1 - ev)  # flip: censored become "events"
    med_fu = float(kmf.median_survival_time_)
    print(f"\n  Reverse-KM median potential follow-up (recurrence): {med_fu:.1f} months  "
          f"(n={len(dur)}, events={int(ev.sum())})")

    out = {
        "endpoint": "rfs_disease (disease-only, death-censored)",
        "model": "Clin+Path linear Cox (penalizer=1.0)",
        "per_seed": per_seed,
        "mean_ibs": mean_ibs, "ibs_range": [min(ibs_vals), max(ibs_vals)],
        "c_index_range": [min(c_vals), max(c_vals)],
        "reverse_km_median_followup_months": med_fu,
    }
    (OUT / "recurrence_calibration.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote {OUT / 'recurrence_calibration.json'}")


if __name__ == "__main__":
    main()
