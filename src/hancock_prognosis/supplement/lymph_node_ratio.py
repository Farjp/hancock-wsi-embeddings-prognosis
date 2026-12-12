"""Lymph-node ratio and recurrence.

Paper: Note S10 (lymph-node ratio, positive over resected lymph nodes: hazard
ratio 1.27 per standard deviation, 95% CI 1.16 to 1.38, p < 10^-7; added to the
Clin+Path model, Delta c +0.008 with interval -0.051 to +0.066 and R^2 0.038).

The Clin+Path model already holds the numbers of positive and resected lymph
nodes. This module asks whether their ratio adds to it, for disease-only
recurrence, in the patients with at least one resected lymph node:
  univariate  Cox model of the standardized ratio alone in all such patients:
              hazard ratio per standard deviation, p value and concordance
              index. The Wald 95% CI of the hazard ratio is reconstructed from
              the hazard ratio and its p value (SE = |ln HR| / z(1 - p/2);
              CI = exp(ln HR +/- 1.96 SE)).
  added to Clin+Path  the first analysis (complementarity.test_c_marginal) with
              the ratio as the added feature: R^2 against the martingale
              residuals of the Clin+Path model, and Delta c with a paired
              event-stratified bootstrap 95% CI, for seeds 42, 7 and 123.
Output: results/lymph_node_ratio/lymph_node_ratio.json
"""
from __future__ import annotations
import json, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from hancock_prognosis import complementarity as SI  # noqa: E402
from hancock_prognosis.data.splits import get_splits, load_split_file  # noqa: E402
from hancock_prognosis.data.preprocessing import build_feature_store   # noqa: E402
from hancock_prognosis.paths import DATA_DIR, REPO_ROOT, load_config, results_dir  # noqa: E402
from lifelines import CoxPHFitter                # noqa: E402
from lifelines.utils import concordance_index    # noqa: E402
from scipy.stats import norm                     # noqa: E402

OUT = results_dir("lymph_node_ratio")
PATH = DATA_DIR / "StructuredData" / "pathological_data.json"


def _lnr_map() -> dict:
    """patient_id -> LNR (positive/resected), defined only when resected>0."""
    out = {}
    for r in json.load(open(PATH)):
        pos, res = r.get("number_of_positive_lymph_nodes"), r.get("number_of_resected_lymph_nodes")
        try:
            pos, res = float(pos), float(res)
        except (TypeError, ValueError):
            continue
        if res and res > 0:
            out[str(r["patient_id"])] = pos / res
    return out


def _clin_store(train_ids):
    cfg = load_config("recurrence")
    return build_feature_store(
        cfg.paths, train_ids=list(train_ids), n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk, target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=False, use_wsi_primary_tumor=False,
        use_clinicopath=True, wsi_aggregation="mean", tma_only=False)


def p1_univariate(lnr):
    cfg = load_config("recurrence")
    ids = sorted({p for v in load_split_file(cfg.paths.split_file).values() for p in v})
    store = _clin_store(ids)
    tgt = store.targets
    rows = [{"duration": float(tgt.loc[p, "duration"]), "event": int(tgt.loc[p, "event"]),
             "lnr": lnr[p]} for p in tgt.index if p in lnr]
    df = pd.DataFrame(rows)
    df["lnr_z"] = (df["lnr"] - df["lnr"].mean()) / df["lnr"].std()
    cph = CoxPHFitter(penalizer=0.0).fit(df[["duration", "event", "lnr_z"]], "duration", "event")
    hr = float(np.exp(cph.params_["lnr_z"]))
    p = float(cph.summary.loc["lnr_z", "p"])
    c = float(concordance_index(df["duration"], -cph.predict_log_partial_hazard(df), df["event"]))
    print(f"  Univariate lymph-node ratio: n={len(df)} events={int(df['event'].sum())}  "
          f"HR(per SD)={hr:.2f}  p={p:.4g}  c={c:.3f}")
    return {"n": len(df), "events": int(df["event"].sum()), "HR_per_SD": hr, "p": p, "c_index": c}


def wald_ci_from_hr_and_p(hr, p, z=1.96):
    """Wald 95% CI of a hazard ratio, reconstructed from the hazard ratio and its
    two-sided p value: SE = |ln HR| / Phi^-1(1 - p/2); CI = exp(ln HR -/+ z SE).
    The Cox fit's own interval is not stored (Note S10 prints this one)."""
    se = abs(np.log(hr)) / norm.isf(p / 2)
    return [float(np.exp(np.log(hr) - z * se)), float(np.exp(np.log(hr) + z * se))]


def _designs_getter(lnr):
    """clinical (101-col) + LNR(1-col) on the SAME resected>0 cohort, full split."""
    def _get(seed):
        cfg = load_config("recurrence")
        tr, _v, te = get_splits(cfg.paths.split_file,
                                val_fraction=cfg.model.val_fraction, val_seed=seed)
        store = _clin_store(tr)
        cdf = store.clinicopathological_features
        def ids_in(ids):
            return [p for p in ids if p in cdf.index and p in lnr and p in store.targets.index]
        a, b = ids_in(tr), ids_in(te)
        mtr = pd.DataFrame({"lnr": [lnr[p] for p in a]}, index=a)
        mte = pd.DataFrame({"lnr": [lnr[p] for p in b]}, index=b)
        return {"clinical_X_tr": cdf.loc[a], "clinical_X_te": cdf.loc[b],
                "modality_X_tr": mtr, "modality_X_te": mte,
                "y_tr": store.targets.loc[a], "y_te": store.targets.loc[b]}
    return _get


def main():
    lnr = _lnr_map()
    print(f"  LNR defined for {len(lnr)} patients (resected>0)")
    p1 = p1_univariate(lnr)
    p1["HR_per_SD_ci95_wald"] = wald_ci_from_hr_and_p(p1["HR_per_SD"], p1["p"])
    print(f"  Wald 95% CI of the hazard ratio, from HR and p: "
          f"{p1['HR_per_SD_ci95_wald'][0]:.2f} to {p1['HR_per_SD_ci95_wald'][1]:.2f}")
    print()
    c = SI.test_c_marginal("LNR (ratio)", _designs_getter(lnr),
                           "Full split, resected>0 (LNR over full baseline w/ counts)")
    r2 = c.get("mean_martingale_r2"); dc = c.get("mean_delta_c")
    lo, hi = c.get("ci_envelope_lo"), c.get("ci_envelope_hi")
    res = {"univariate": p1,
           "added_to_clin_path": {"mean_delta_c": dc, "ci_envelope": [lo, hi],
                                  "mean_martingale_r2": r2}}
    (OUT / "lymph_node_ratio.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\n  wrote {(OUT / 'lymph_node_ratio.json').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
