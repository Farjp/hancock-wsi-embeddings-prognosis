"""Clin+Path model versus the staging-only model, cancer-specific survival.

Paper: Results, "Clin+Path Model Performance" (mean c 0.7705, printed as 0.771;
see README.md, "Differences from the printed paper") and "Staging-Only
Model" (mean c 0.652 and 0.647; per-seed Delta c +0.144, +0.117, +0.096);
Table 1, last row (the 95% CIs printed there come from paired_bootstrap.py,
with 10,000 resamples).

Three penalized Cox models (lifelines, penalizer 1.0) are fitted on the
training patients of each seed (42, 7, 123) and scored on the same 152 test
patients. All three use the same encoded clinical and pathology-report
features:
  * full        : the Clin+Path model, every clinical and pathology-report feature
  * staging     : the staging-only model, pathological T and N categories only
  * staging_demo: the staging-only model plus age and sex
For each seed, an event-stratified paired bootstrap (500 resamples) gives the
95% CI of Delta c = c(full) - c(staging model).
Output: results/clinpath_vs_staging/clinpath_vs_staging.json
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler

from hancock_prognosis.data.splits import get_splits  # noqa: E402
from hancock_prognosis.data.preprocessing import build_feature_store  # noqa: E402
from hancock_prognosis.paths import load_config, results_dir  # noqa: E402

OUT_DIR = results_dir("clinpath_vs_staging")
SEEDS = [42, 7, 123]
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


def _select_columns(all_cols, kind):
    """Carve a feature-column subset out of the encoded clinicopath frame."""
    staging = [c for c in all_cols if c.startswith("pT_stage") or c.startswith("pN_stage")]
    if kind == "full":
        return list(all_cols)
    if kind == "staging":
        return staging
    if kind == "staging_demo":
        demo = [c for c in all_cols
                if c == "age_at_initial_diagnosis" or c.startswith("sex")]
        return staging + demo
    raise ValueError(kind)


def _fit_predict(df_tr_full, df_te_full, y_tr, cols):
    """Fit L2 Cox on `cols`, return test risk scores, as for the Clin+Path model:
    variance filter -> StandardScaler(fit on train) -> CoxPHFitter(penalizer=1)."""
    X_tr = df_tr_full[cols].values.astype(np.float32)
    X_te = df_te_full[cols].values.astype(np.float32)
    var = X_tr.var(axis=0)
    keep = var > 1e-8
    X_tr, X_te = X_tr[:, keep], X_te[:, keep]

    sc = StandardScaler()
    Xt = sc.fit_transform(X_tr)
    Xv = sc.transform(X_te)
    names = [f"f{i}" for i in range(Xt.shape[1])]
    dtr = pd.DataFrame(Xt, columns=names)
    dtr["duration"] = y_tr["duration"].values
    dtr["event"] = y_tr["event"].astype(int).values
    cph = CoxPHFitter(penalizer=COX_PENALIZER_PLAIN)
    cph.fit(dtr, duration_col="duration", event_col="event", show_progress=False)
    return cph.predict_partial_hazard(pd.DataFrame(Xv, columns=names)).values, int(keep.sum())


def _paired_bootstrap(d, e, risk_a, risk_b, rng):
    """Event-stratified paired bootstrap of Delta_c = c_a - c_b on identical resamples."""
    ev, cn = np.where(e == 1)[0], np.where(e == 0)[0]
    deltas = []
    for _ in range(N_BOOTSTRAP):
        idx = np.concatenate([rng.choice(ev, len(ev), replace=True),
                              rng.choice(cn, len(cn), replace=True)])
        try:
            ca = concordance_index(d[idx], -risk_a[idx], e[idx])
            cb = concordance_index(d[idx], -risk_b[idx], e[idx])
            deltas.append(ca - cb)
        except Exception:
            continue
    deltas = np.asarray(deltas)
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def main():
    print("=" * 78)
    print("Clin+Path model vs the staging-only model (cancer-specific survival)")
    print("=" * 78)
    rng = np.random.default_rng(BOOTSTRAP_RNG_SEED)
    kinds = ["full", "staging", "staging_demo"]
    per_seed = []

    for seed in SEEDS:
        cfg = load_config("css")
        train_ids, _v, test_ids = get_splits(
            cfg.paths.split_file, val_fraction=cfg.model.val_fraction, val_seed=seed)
        store, _ = _build_store(list(train_ids))
        df = store.clinicopathological_features
        all_cols = list(df.columns)

        tr = [p for p in train_ids if p in df.index and p in store.targets.index]
        te = [p for p in test_ids if p in df.index and p in store.targets.index]
        df_tr, df_te = df.loc[tr], df.loc[te]
        y_tr, y_te = store.targets.loc[tr], store.targets.loc[te]
        d = np.asarray(y_te["duration"].values)
        e = np.asarray(y_te["event"].astype(int).values)

        risks, cs, ndims = {}, {}, {}
        for k in kinds:
            cols = _select_columns(all_cols, k)
            r, nd = _fit_predict(df_tr, df_te, y_tr, cols)
            risks[k] = np.asarray(r)
            cs[k] = float(concordance_index(d, -risks[k], e))
            ndims[k] = nd

        row = {"seed": seed, "n_test": len(te), "n_events": int(e.sum()),
               "n_encoded_full": len(all_cols),
               "c": cs, "n_dims_fit": ndims}
        for thin in ("staging", "staging_demo"):
            lo, hi = _paired_bootstrap(d, e, risks["full"], risks[thin], rng)
            row[f"delta_full_minus_{thin}"] = {
                "point": cs["full"] - cs[thin], "ci_lo": lo, "ci_hi": hi,
                "excludes_zero": lo > 0 or hi < 0}
        per_seed.append(row)
        print(f"  seed={seed:>3} n_test={len(te)} ev={int(e.sum())} | "
              f"full={cs['full']:.4f} staging={cs['staging']:.4f} "
              f"staging+demo={cs['staging_demo']:.4f} | "
              f"dims full/stg={ndims['full']}/{ndims['staging']}")
        for thin in ("staging", "staging_demo"):
            g = row[f"delta_full_minus_{thin}"]
            print(f"        Delta(full-{thin}) = {g['point']:+.4f} "
                  f"[{g['ci_lo']:+.4f}, {g['ci_hi']:+.4f}] "
                  f"{'EXCLUDES 0' if g['excludes_zero'] else 'spans 0'}")

    agg = {k: mean(r["c"][k] for r in per_seed) for k in kinds}
    agg_delta = {thin: mean(r[f"delta_full_minus_{thin}"]["point"] for r in per_seed)
                 for thin in ("staging", "staging_demo")}
    print("\n  Mean across seeds:")
    for k in kinds:
        print(f"    c_{k:<13} = {agg[k]:.4f}")
    for thin in ("staging", "staging_demo"):
        print(f"    Delta(full-{thin}) = {agg_delta[thin]:+.4f}")

    out = {
        "protocol": "lifelines L2 Cox penalizer=1.0; seeds 42/7/123; n_test=152 full cohort; "
                    "event-stratified paired bootstrap B=500; feature subsets carved from the "
                    "identical encoded strict-baseline clinicopathological store.",
        "staging_definition": "pT_stage* + pN_stage* one-hots (bare AJCC T/N stage).",
        "staging_demo_definition": "staging + age_at_initial_diagnosis + sex.",
        "per_seed": per_seed,
        "mean_c": agg,
        "mean_delta_full_minus_thin": agg_delta,
    }
    (OUT_DIR / "clinpath_vs_staging.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote {OUT_DIR/'clinpath_vs_staging.json'}")


if __name__ == "__main__":
    main()
