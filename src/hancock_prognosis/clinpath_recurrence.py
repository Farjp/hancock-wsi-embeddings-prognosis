"""Clin+Path model for disease-only recurrence: concordance index and bootstrap intervals.

Paper: Results, "Clin+Path Model Performance" (c = 0.720 for recurrence in 148
test patients with 35 events; the three seeds' 95% CIs together span 0.609 to
0.818); Supplementary Note S9 (the mean bootstrap standard deviation, 0.047,
gives the minimum detectable effect for recurrence).

A penalized Cox model (lifelines, penalizer 1.0) is fitted on the training
patients of each seed (42, 7, 123), using every encoded clinical and
pathology-report feature, with recurrence as the endpoint (recurrence,
metastasis or progression; death without it is censored). It is scored on the
same 148 test patients, and 500 event-stratified bootstrap resamples of the
test patients give the 95% CI and the standard deviation of the concordance index.
Output: results/clinpath_recurrence/clinpath_recurrence.json
"""
from __future__ import annotations

import json
from statistics import mean

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler

from hancock_prognosis.data.splits import get_splits  # noqa: E402
from hancock_prognosis.data.preprocessing import build_feature_store  # noqa: E402
from hancock_prognosis.paths import SEEDS, load_config, results_dir  # noqa: E402

OUT_DIR = results_dir("clinpath_recurrence")
N_BOOTSTRAP = 500
COX_PENALIZER_PLAIN = 1.0
BOOTSTRAP_RNG_SEED = 20260505


def _build_store(fit_ids):
    cfg = load_config("recurrence")
    store = build_feature_store(
        cfg.paths,
        train_ids=fit_ids,
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True,
        use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk,
        target_kind=cfg.model.target_kind,   # rfs_disease
        use_wsi_lymphnode=False,
        use_wsi_primary_tumor=False,
        use_clinicopath=True,
        wsi_aggregation="mean",
        tma_only=False,
    )
    return store, cfg


def _xy(store, ids):
    df = store.clinicopathological_features
    kept = [pid for pid in ids if pid in df.index and pid in store.targets.index]
    X = df.loc[kept].values.astype(np.float32)
    y = store.targets.loc[kept]
    return X, y, kept


def _fit_cox_get_test_scores(seed):
    cfg = load_config("recurrence")
    train_ids, _val_ids, test_ids = get_splits(
        cfg.paths.split_file, val_fraction=cfg.model.val_fraction, val_seed=seed,
    )
    store, _ = _build_store(list(train_ids))
    X_tr, y_tr, _ = _xy(store, train_ids)
    X_te, y_te, _ = _xy(store, test_ids)

    var = X_tr.var(axis=0)
    keep = var > 1e-8
    X_tr, X_te = X_tr[:, keep], X_te[:, keep]

    sc = StandardScaler()
    Xt = sc.fit_transform(X_tr)
    Xv = sc.transform(X_te)
    cols = [f"f{i}" for i in range(Xt.shape[1])]
    df_tr = pd.DataFrame(Xt, columns=cols)
    df_tr["duration"] = y_tr["duration"].values
    df_tr["event"] = y_tr["event"].astype(int).values
    cph = CoxPHFitter(penalizer=COX_PENALIZER_PLAIN)
    cph.fit(df_tr, duration_col="duration", event_col="event", show_progress=False)
    risk_te = cph.predict_partial_hazard(pd.DataFrame(Xv, columns=cols)).values
    return (np.asarray(y_te["duration"].values),
            np.asarray(y_te["event"].astype(int).values),
            np.asarray(risk_te))


def _bootstrap_ci(durations, events, risk, B=N_BOOTSTRAP, rng=None):
    if rng is None:
        rng = np.random.default_rng(BOOTSTRAP_RNG_SEED)
    point = float(concordance_index(durations, -risk, events))
    ev_idx = np.where(events == 1)[0]
    cn_idx = np.where(events == 0)[0]
    samples = []
    for _ in range(B):
        be = rng.choice(ev_idx, size=len(ev_idx), replace=True)
        bc = rng.choice(cn_idx, size=len(cn_idx), replace=True)
        idx = np.concatenate([be, bc])
        try:
            samples.append(float(concordance_index(durations[idx], -risk[idx], events[idx])))
        except Exception:
            continue
    samples = np.asarray(samples)
    lo, hi = float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))
    return point, lo, hi, hi - lo, samples


def main():
    print("=" * 78)
    print("Clin+Path model, recurrence (disease-only, death-censored): bootstrap CI")
    print("=" * 78)
    rng = np.random.default_rng(BOOTSTRAP_RNG_SEED)
    per_seed = []
    for seed in SEEDS:
        d, e, r = _fit_cox_get_test_scores(seed)
        point, lo, hi, w, samples = _bootstrap_ci(d, e, r, rng=rng)
        per_seed.append({
            "seed": seed, "n_test": int(len(d)), "n_events": int(e.sum()),
            "c_index": point, "ci_lower": lo, "ci_upper": hi, "ci_width": w,
            "ci_half_width": w / 2,
            "bootstrap_mean": float(samples.mean()),
            "bootstrap_std": float(samples.std(ddof=1)),
        })
        print(f"  seed={seed:>3}  n_test={len(d)}  events={int(e.sum())}  "
              f"c={point:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  half-width=±{w/2:.4f}")
    mean_c = mean(s["c_index"] for s in per_seed)
    mean_hw = mean(s["ci_half_width"] for s in per_seed)
    c_vals = [s["c_index"] for s in per_seed]
    print(f"\n  Across seeds: mean c={mean_c:.4f}  range [{min(c_vals):.4f}, {max(c_vals):.4f}]  "
          f"mean CI half-width=±{mean_hw:.4f}")

    out = {
        "endpoint": "rfs_disease (disease-only, death-censored)",
        "cohort": "full in-distribution (dataset_split_in.json)",
        "penalizer": COX_PENALIZER_PLAIN, "B": N_BOOTSTRAP, "stratified_by": "event",
        "per_seed": per_seed,
        "mean_c_index": mean_c,
        "c_index_range": [min(c_vals), max(c_vals)],
        "mean_ci_half_width": mean_hw,
    }
    out_path = OUT_DIR / "clinpath_recurrence.json"
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
