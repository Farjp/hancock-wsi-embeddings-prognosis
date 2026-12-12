"""Bootstrap interval of the Clin+Path model's concordance index, cancer-specific survival.

Paper: Results, "Clin+Path Model Performance" (the three seeds' 95% CIs together
span 0.684 to 0.839); Supplementary Note S9 (the standard error of the
concordance index, 0.0369 for 25 events, is the mean of the three bootstrap
standard deviations written here and read by power.py).

A penalized Cox model (lifelines, penalizer 1.0) is fitted on the training
patients of each seed (42, 7, 123), using every encoded clinical and
pathology-report feature, and scored on the same 152 test patients (25 events).
500 event-stratified bootstrap resamples of the test patients give the 95% CI
and the standard deviation of the concordance index.
Output: results/clinpath_ci/clinpath_ci.json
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

OUT_DIR = results_dir("clinpath_ci")
COX_PENALIZER_PLAIN = 1.0
N_BOOTSTRAP = 500
BOOTSTRAP_RNG_SEED = 20260505


def _build_store(fit_ids):
    cfg = load_config("css")
    return build_feature_store(
        cfg.paths,
        train_ids=fit_ids,
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True,
        use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk,
        target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=False,
        use_wsi_primary_tumor=False,
        use_clinicopath=True,
        wsi_aggregation="mean",
        tma_only=False,
    ), cfg


def _xy(store, ids):
    df = store.clinicopathological_features
    kept = [pid for pid in ids if pid in df.index and pid in store.targets.index]
    X = df.loc[kept].values.astype(np.float32)
    y = store.targets.loc[kept]
    return X, y, kept


def _fit_cox_get_test_scores(seed):
    """Return (durations, events, risk_scores) on the test set for a seed."""
    cfg_paths = load_config("css").paths
    cfg_model = load_config("css").model
    train_ids, _val_ids, test_ids = get_splits(
        cfg_paths.split_file,
        val_fraction=cfg_model.val_fraction,
        val_seed=seed,
    )
    store, _ = _build_store(list(train_ids))
    X_tr, y_tr, _ = _xy(store, train_ids)
    X_te, y_te, _ = _xy(store, test_ids)

    var = X_tr.var(axis=0)
    keep = var > 1e-8
    X_tr = X_tr[:, keep]
    X_te = X_te[:, keep]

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
    """Stratified-by-event bootstrap CI of c-index. Returns (point, lo, hi, ci_width, samples)."""
    if rng is None:
        rng = np.random.default_rng(BOOTSTRAP_RNG_SEED)
    point = float(concordance_index(durations, -risk, events))
    n = len(durations)
    ev_idx = np.where(events == 1)[0]
    cn_idx = np.where(events == 0)[0]

    samples = []
    for _ in range(B):
        be = rng.choice(ev_idx, size=len(ev_idx), replace=True)
        bc = rng.choice(cn_idx, size=len(cn_idx), replace=True)
        idx = np.concatenate([be, bc])
        try:
            c = concordance_index(durations[idx], -risk[idx], events[idx])
            samples.append(float(c))
        except Exception:
            continue
    samples = np.asarray(samples)
    lo, hi = float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))
    return point, lo, hi, hi - lo, samples


def bootstrap_per_seed():
    print("=" * 78)
    print("Bootstrap CI of the Clin+Path model's concordance index (cancer-specific survival)")
    print("=" * 78)
    rng = np.random.default_rng(BOOTSTRAP_RNG_SEED)
    per_seed = []
    for seed in SEEDS:
        d, e, r = _fit_cox_get_test_scores(seed)
        n_ev = int(e.sum())
        point, lo, hi, w, samples = _bootstrap_ci(d, e, r, rng=rng)
        per_seed.append({
            "seed": seed, "n_test": int(len(d)), "n_events": n_ev,
            "c_index": point, "ci_lower": lo, "ci_upper": hi, "ci_width": w,
            "bootstrap_mean": float(samples.mean()),
            "bootstrap_std": float(samples.std(ddof=1)),
        })
        print(f"  seed={seed:>3}  n_test={len(d)}  events={n_ev}  "
              f"c={point:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  width={w:.4f}")
    mean_c = mean(r["c_index"] for r in per_seed)
    mean_w = mean(r["ci_width"] for r in per_seed)
    print(f"\n  Across seeds: mean c={mean_c:.4f}  mean CI width={mean_w:.4f}")
    return {
        "per_seed": per_seed,
        "mean_c_index": mean_c,
        "mean_ci_width": mean_w,
        "B": N_BOOTSTRAP,
        "stratified_by": "event",
    }


def main():
    out = bootstrap_per_seed()
    (OUT_DIR / "clinpath_ci.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote {OUT_DIR / 'clinpath_ci.json'}")


if __name__ == "__main__":
    main()
