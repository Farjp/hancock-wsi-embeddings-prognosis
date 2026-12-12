"""Proportional hazards of nodal category for recurrence.

Paper: Note S10 (scaled Schoenfeld p values of 0.87 for N2 and 0.95 for N3;
hazard ratios of 1.25, 1.74 and 3.90 for N1, N2 and N3).

Tests whether the effect of nodal category on disease-only recurrence stays
constant over follow-up, with the Grambsch-Therneau scaled Schoenfeld test
(lifelines proportional_hazard_test, rank time transform). Cox model
(penalty 0.01) of the patients with a known pT category (pT1 to pT4), pN
category (pN0 to pN3), age, tumor site and sex (598 patients, 139 recurrences),
with age (standardized), high pT (pT3 or pT4), N1, N2 and N3 (N0 as reference),
oropharyngeal tumor and male sex. A covariate violates proportional hazards
when its p value is below 0.05.
Output: results/nodal_category_ph/nodal_category_ph.json
"""
from __future__ import annotations
import json, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from hancock_prognosis.data.splits import load_split_file      # noqa: E402
from hancock_prognosis.data.preprocessing import build_feature_store  # noqa: E402
from hancock_prognosis.paths import DATA_DIR, REPO_ROOT, load_config, results_dir  # noqa: E402
from lifelines import CoxPHFitter                # noqa: E402
from lifelines.statistics import proportional_hazard_test  # noqa: E402

OUT = results_dir("nodal_category_ph")
CLIN = DATA_DIR / "StructuredData" / "clinical_data.json"
PATH = DATA_DIR / "StructuredData" / "pathological_data.json"


def _collapse_n(pn: str):
    if pn is None: return None
    pn = pn.replace("pN", "N")
    if pn.startswith("NX"): return None
    if pn.startswith("N0"): return "N0"
    if pn.startswith("N1"): return "N1"
    if pn.startswith("N2"): return "N2"
    if pn.startswith("N3"): return "N3"
    return None


def _t_high(pt: str):
    if pt is None: return None
    pt = pt.replace("pT", "T")
    if pt.startswith(("T1", "T2")): return 0
    if pt.startswith(("T3", "T4")): return 1
    return None


def main():
    # full in-distribution cohort; targets on rfs_disease
    cfg = load_config("recurrence")
    ids = sorted({p for v in load_split_file(cfg.paths.split_file).values() for p in v})
    store = build_feature_store(
        cfg.paths, train_ids=ids, n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk, target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=False, use_wsi_primary_tumor=False,
        use_clinicopath=True, wsi_aggregation="mean", tma_only=False)
    tgt = store.targets  # duration, event (rfs_disease)

    clin = {str(r["patient_id"]): r for r in json.load(open(CLIN))}
    path = {str(r["patient_id"]): r for r in json.load(open(PATH))}

    rows = []
    for pid in tgt.index:
        if pid not in clin or pid not in path:
            continue
        n = _collapse_n(path[pid].get("pN_stage"))
        t = _t_high(path[pid].get("pT_stage"))
        age = clin[pid].get("age_at_initial_diagnosis")
        site = path[pid].get("primary_tumor_site")
        sex = clin[pid].get("sex")
        if n is None or t is None or age is None or site is None or sex is None:
            continue
        rows.append({
            "duration": float(tgt.loc[pid, "duration"]),
            "event": int(tgt.loc[pid, "event"]),
            "age": float(age), "t_high": t,
            "N": n, "site_opc": 1 if site == "Oropharynx" else 0,
            "sex_male": 1 if sex == "male" else 0,
        })
    df = pd.DataFrame(rows)
    df["age_z"] = (df["age"] - df["age"].mean()) / df["age"].std()
    for lvl in ["N1", "N2", "N3"]:
        df[lvl] = (df["N"] == lvl).astype(int)
    design = df[["duration", "event", "age_z", "t_high", "N1", "N2", "N3",
                 "site_opc", "sex_male"]].copy()

    n_by_N = df["N"].value_counts().to_dict()
    ev_by_N = df.groupby("N")["event"].sum().to_dict()
    print(f"  cohort n={len(design)}  events={int(design['event'].sum())}")
    print(f"  N distribution: {n_by_N}")
    print(f"  events by N: {ev_by_N}")

    cph = CoxPHFitter(penalizer=0.01).fit(design, "duration", "event")
    zph = proportional_hazard_test(cph, design, time_transform="rank")
    tbl = zph.summary  # index=covariate, cols include test_statistic, p
    print("\n  Grambsch-Therneau scaled-Schoenfeld PH test (rank time):")
    per_cov = {}
    for cov in tbl.index:
        p = float(tbl.loc[cov, "p"]); ts = float(tbl.loc[cov, "test_statistic"])
        hr = float(np.exp(cph.params_.get(cov, np.nan)))
        viol = p < 0.05
        per_cov[cov] = {"test_statistic": ts, "p": p, "HR": hr, "ph_violated": viol}
        flag = "  <-- PH VIOLATED" if viol else ""
        print(f"    {cov:<10} HR={hr:5.2f}  Schoenfeld χ²={ts:6.3f}  p={p:.4f}{flag}")

    n2_viol = per_cov.get("N2", {}).get("ph_violated", False)
    n3_viol = per_cov.get("N3", {}).get("ph_violated", False)
    res = {"endpoint": "rfs_disease", "cohort_n": len(design),
           "events": int(design["event"].sum()), "n_by_N": n_by_N, "events_by_N": ev_by_N,
           "per_covariate": per_cov, "N2_violated": n2_viol, "N3_violated": n3_viol}
    (OUT / "nodal_category_ph.json").write_text(json.dumps(res, indent=2))
    print(f"\n  wrote {(OUT / 'nodal_category_ph.json').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
