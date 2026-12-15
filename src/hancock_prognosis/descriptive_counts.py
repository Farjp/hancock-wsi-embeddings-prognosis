"""Counts and checks that the paper prints and no other module computes.

Paper, Methods 2.1 ("Cohort and Endpoints"): 741 of the 763 patients recorded as squamous cell
carcinoma, 20 with no type recorded and 2 with another type; surgery a median
of 25 days (interquartile range, 14 to 36) after diagnosis.

Note S7: the number of positive lymph nodes is missing for 152 patients, all
recorded with 0 resected lymph nodes and as NX; infiltration depth is missing
for 137 patients (by tumor site), and 1 other patient has a recorded depth of
0 mm.

Note S9 and Table S5: the minimum detectable paired Delta c at 80% power, by
the formula of power.py (rho = 0.7), for the test events of each
cancer-specific comparison (0.080 for 25 events, 0.082 for 24, 0.100 for 16,
0.107 for 14, 0.111 for 13 and 0.179 for 5) and, for recurrence, for the
recurrence model's own bootstrap standard error at its 35 test events (the
output gives it from the unrounded standard error and from the standard error
rounded to 0.047).

Notes S9 and S12: in the four WSI comparisons, the Pearson correlation between
the test patients' risk scores (log partial hazards) of the Clin+Path model and
of the model with the added modality, per seed, in the main and the first
analysis.

Note S15: days from diagnosis to first treatment are 0 for 56 patients (median
and interquartile range with and without them); the 124 cancer-specific events
(16%), of which 9 are deaths of unknown cause (3 in the test set, so 115 and 22
events if they were censored); the 22 patients not recorded as squamous cell
carcinoma (4 in the test set, none with an event for either outcome); the
median time to recurrence among the 175 recurrences (11.2 months);
recurrence-free survival, which counts any death as an event (293 events in the
753 patients, 118 of them deaths without a recorded recurrence, and 56 events
in the 148 test patients); the events per feature of the Clin+Path model (0.7
to 1.4) and per principal component (3.3 to 6.6) in the training patients of
each fit; and the share of a coefficient that a penalty of 1 keeps (about 14%),
checked on simulated data with 85 events in 520 patients. The paper's text
calls that simulation "our check"; it was not kept as a script, and this
function is a new script for the same check.

Run after 02_clinpath_model_ci.py, 03_clinpath_model_recurrence.py,
04_wsi_comparisons.py and S12_design_comparison.py, whose outputs it reads.
Output: results/descriptive_counts/descriptive_counts.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from hancock_prognosis import clinpath_ci, clinpath_recurrence
from hancock_prognosis import complementarity as SI
from hancock_prognosis import wsi_comparisons as NS
from hancock_prognosis.data import preprocessing as PP
from hancock_prognosis.data.splits import get_splits
from hancock_prognosis.paths import RESULTS_DIR, SEEDS, load_config, results_dir

OUT = results_dir("descriptive_counts")
SCORES = RESULTS_DIR / "wsi_comparisons" / "scores_local.json"
NS_FILE = RESULTS_DIR / "wsi_comparisons" / "wsi_comparisons.json"
DS_FILE = RESULTS_DIR / "design_comparison" / "design_comparison.json"
REC_CI_FILE = RESULTS_DIR / "clinpath_recurrence" / "clinpath_recurrence.json"
RHO = 0.7
N_COMPONENTS = SI.PCA_K
WSI_FITS = (("css_pt", "primary_tumor", "os"), ("css_ln", "lymphnode", "os"),
            ("rec_pt", "primary_tumor", "rfs_disease"), ("rec_ln", "lymphnode", "rfs_disease"))


def _quartiles(values) -> dict:
    q1, med, q3 = np.percentile(np.asarray(values, dtype=float), [25, 50, 75])
    return {"median": float(med), "q1": float(q1), "q3": float(q3)}


def _tables():
    cfg = load_config("css")
    clin = PP.load_clinical(Path(cfg.paths.clinical_json))
    path = PP.load_pathological(Path(cfg.paths.pathological_json))
    _tr, _v, test = get_splits(cfg.paths.split_file, val_fraction=cfg.model.val_fraction,
                               val_seed=SEEDS[0])
    return cfg, clin, path, set(test)


def histology(path: pd.DataFrame, test: set, css: pd.DataFrame, rec: pd.DataFrame) -> dict:
    """Recorded histologic types, and the patients not recorded as squamous cell
    carcinoma in the test set with their events."""
    h = path["histologic_type"]
    scc = h.fillna("").str.startswith("SCC")
    other = path.index[~scc]
    other_test = sorted(p for p in other if p in test)
    return {
        "n_patients": int(len(path)),
        "squamous_cell_carcinoma": int(scc.sum()),
        "no_type_recorded": int(h.isna().sum()),
        "another_type": int((~scc & h.notna()).sum()),
        "not_squamous": int(len(other)),
        "not_squamous_in_test_set": len(other_test),
        "their_cancer_specific_events": int(css.loc[other_test, "event"].sum()),
        "their_recurrences": int(rec.reindex(other_test)["event"].fillna(0).sum()),
    }


def missing_values(path: pd.DataFrame) -> dict:
    """The two numeric pathology fields with missing values (Note S7)."""
    pos = pd.to_numeric(path["number_of_positive_lymph_nodes"], errors="coerce")
    res = pd.to_numeric(path["number_of_resected_lymph_nodes"], errors="coerce")
    depth = pd.to_numeric(path["infiltration_depth_in_mm"], errors="coerce")
    no_pos = pos.isna()
    no_depth = depth.isna()
    return {
        "positive_nodes_missing": int(no_pos.sum()),
        "of_them_resected_nodes_0": int((res[no_pos] == 0).sum()),
        "of_them_NX": int((path.loc[no_pos, "pN_stage"] == "NX").sum()),
        "infiltration_depth_missing": int(no_depth.sum()),
        "infiltration_depth_missing_by_site":
            {str(k): int(v) for k, v in path.loc[no_depth, "primary_tumor_site"].value_counts().items()},
        "infiltration_depth_recorded_0": int((depth == 0).sum()),
    }


def wait_for_treatment(clin: pd.DataFrame) -> dict:
    """Days from diagnosis to first treatment, with and without the patients
    recorded as 0 (diagnosis confirmed outside the center)."""
    wait = pd.to_numeric(clin["days_to_first_treatment"], errors="coerce")
    return {"n_patients": int(wait.notna().sum()),
            "n_zero": int((wait == 0).sum()),
            "all_patients": _quartiles(wait.dropna()),
            "without_zero": _quartiles(wait[wait > 0])}


def cancer_specific_events(clin: pd.DataFrame, css: pd.DataFrame, test: set) -> dict:
    """The cancer-specific events, and the deaths of unknown cause among them."""
    cause = clin["survival_status_with_cause"]
    unknown = clin.index[cause == "deceased"]
    test_ids = [p for p in css.index if p in test]
    n_events, n_test_events = int(css["event"].sum()), int(css.loc[test_ids, "event"].sum())
    unknown_test = int(sum(p in test for p in unknown))
    return {
        "n_patients": int(len(css)), "events": n_events,
        "events_percent": round(100 * n_events / len(css), 1),
        "deaths": int(cause.str.startswith("deceased").sum()),
        "unknown_cause_deaths": int(len(unknown)),
        "unknown_cause_deaths_counted_as_events": int(css.loc[unknown, "event"].sum()),
        "test_patients": len(test_ids), "test_events": n_test_events,
        "unknown_cause_deaths_in_test_set": unknown_test,
        "events_if_unknown_censored": n_events - int(css.loc[unknown, "event"].sum()),
        "test_events_if_unknown_censored": n_test_events - unknown_test,
    }


def recurrence_counts(clin: pd.DataFrame, rec: pd.DataFrame, test: set) -> dict:
    """Time to recurrence (deaths censored) against recurrence-free survival
    (any death is an event), on the same patients."""
    rfs = PP._build_rfs_targets(clin)
    if sorted(rfs.index) != sorted(rec.index):
        raise RuntimeError("the two recurrence outcomes keep different patients")
    rfs = rfs.loc[rec.index]
    test_ids = [p for p in rec.index if p in test]
    deaths_first = (rfs["event"] == 1) & (rec["event"] == 0)
    return {
        "n_patients": int(len(rec)), "recurrences": int(rec["event"].sum()),
        "median_months_to_recurrence_among_recurrences":
            float(rec.loc[rec["event"] == 1, "duration"].median()),
        "recurrence_free_survival_events": int(rfs["event"].sum()),
        "deaths_without_recorded_recurrence": int(deaths_first.sum()),
        "test_patients": len(test_ids),
        "test_recurrences": int(rec.loc[test_ids, "event"].sum()),
        "test_recurrence_free_survival_events": int(rfs.loc[test_ids, "event"].sum()),
    }


def detectable_effects() -> dict:
    """Minimum detectable paired Delta c at 80% power (power.py's formula,
    rho = 0.7) for the test events of each printed comparison."""
    from hancock_prognosis import power  # reads results/clinpath_ci/ on import

    ns = json.loads(NS_FILE.read_text())
    rows = [{"comparison": "all_test_patients", "test_patients": 152, "test_events": 25}]
    for cell in ("css_pt", "css_ln"):
        for group, n in ns["cells"][cell]["test_counts"].items():
            if group != "NX" and n["n_events"] > 0:
                rows.append({"comparison": f"{cell}_{group}", "test_patients": n["n"],
                             "test_events": n["n_events"]})
    both = json.loads(DS_FILE.read_text())["full"]["CSS / LN WSI"]["nested"]["per_seed"][0]
    rows.append({"comparison": "both_slide_types_323", "test_patients": both["n_test"],
                 "test_events": both["n_events"]})
    for r in rows:
        r["detectable_delta_c"] = power.mde_analytical(r["test_events"], RHO)
    rec = json.loads(REC_CI_FILE.read_text())["per_seed"]
    se_rec = sum(r["bootstrap_std"] for r in rec) / len(rec)
    factor = (power.Z_ALPHA_2 + power.Z_BETA) * np.sqrt(2.0 * (1.0 - RHO))
    return {"cancer_specific": rows, "se_anchor_25_events": power.SE_REF,
            "recurrence": {"test_patients": rec[0]["n_test"], "test_events": rec[0]["n_events"],
                           "bootstrap_se": se_rec, "detectable_delta_c": factor * se_rec,
                           "detectable_delta_c_with_se_0_047": factor * 0.047}}


def risk_score_correlations() -> dict:
    """Pearson correlation of the two models' test risk scores, per WSI fit."""
    scores = json.loads(SCORES.read_text())
    out = {}
    for design, name in (("nested", "main_analysis"), ("main", "first_analysis")):
        rows = [{"comparison": cell, "seed": r["seed"],
                 "r": float(np.corrcoef(r["risk_baseline_te"], r["risk_augmented_te"])[0, 1])}
                for cell in scores for r in scores[cell][design]]
        out[name] = {"fits": rows, "min": min(r["r"] for r in rows), "max": max(r["r"] for r in rows)}
    return out


def events_per_feature() -> dict:
    """Events in the training patients of each Clin+Path fit, per Clin+Path
    feature left after the variance filter and per principal component."""
    rows = []
    for name, module, endpoint in (("css_all", clinpath_ci, "css"),
                                   ("rec_all", clinpath_recurrence, "recurrence")):
        cfg = load_config(endpoint)
        for seed in SEEDS:
            tr, _v, _te = get_splits(cfg.paths.split_file, val_fraction=cfg.model.val_fraction,
                                     val_seed=seed)
            store, _ = module._build_store(list(tr))
            X, y, kept = module._xy(store, tr)
            rows.append({"fit": name, "seed": seed, "train_patients": len(kept),
                         "train_events": int(y["event"].astype(int).sum()),
                         "features": int((X.var(axis=0) > 1e-8).sum())})
    for name, modality, target_kind in WSI_FITS:
        get = NS.designs_getter(modality, target_kind)
        for seed in SEEDS:
            d = get(seed)
            cols, _ = SI._filter_train_only(d["clinical_X_tr"])
            rows.append({"fit": name, "seed": seed, "train_patients": int(len(d["y_tr"])),
                         "train_events": int(d["y_tr"]["event"].astype(int).sum()),
                         "features": len(cols)})
    for r in rows:
        r["events_per_feature"] = r["train_events"] / r["features"]
    wsi = [r for r in rows if not r["fit"].endswith("_all")]
    return {"fits": rows,
            "events_per_feature_min": min(r["events_per_feature"] for r in rows),
            "events_per_feature_max": max(r["events_per_feature"] for r in rows),
            "css_all_features": sorted({r["features"] for r in rows if r["fit"] == "css_all"}),
            "wsi_fit_train_events_min": min(r["train_events"] for r in wsi),
            "wsi_fit_train_events_max": max(r["train_events"] for r in wsi),
            "events_per_component_min": min(r["train_events"] for r in wsi) / N_COMPONENTS,
            "events_per_component_max": max(r["train_events"] for r in wsi) / N_COMPONENTS}


def penalty_shrinkage(n: int = 520, events: int = 85, beta: float = 0.2,
                      replicates: int = 200, seed: int = 20260502) -> dict:
    """Share of a single standardized feature's unpenalized Cox coefficient
    kept at penalty 1 in lifelines, which multiplies the penalty by the number
    of patients. Each replicate draws exponential event times with log hazard
    ratio beta per standard deviation and censors all but the first `events`
    times. The first-order value is events / (events + n x penalty)."""
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(replicates):
        x = rng.standard_normal(n)
        x = (x - x.mean()) / x.std()
        t = rng.exponential(1.0 / np.exp(beta * x))
        cut = np.sort(t)[events - 1]
        df = pd.DataFrame({"x": x, "T": np.minimum(t, cut), "E": (t <= cut).astype(int)})
        b0 = CoxPHFitter(penalizer=0.0).fit(df, "T", "E").params_["x"]
        b1 = CoxPHFitter(penalizer=1.0).fit(df, "T", "E").params_["x"]
        ratios.append(b1 / b0)
    return {"patients": n, "events": events, "log_hazard_ratio": beta, "replicates": replicates,
            "seed": seed, "mean_share_kept": float(np.mean(ratios)),
            "first_order_share": events / (events + n)}


def main() -> int:
    warnings.filterwarnings("ignore")
    cfg, clin, path, test = _tables()
    css, _bins = PP.extract_survival_targets(clin, target_kind="os",
                                             competing_risk=cfg.model.competing_risk)
    rec = PP._build_disease_recurrence_targets(clin)
    out = {
        "histology": histology(path, test, css, rec),
        "missing_values": missing_values(path),
        "days_to_first_treatment": wait_for_treatment(clin),
        "cancer_specific_events": cancer_specific_events(clin, css, test),
        "recurrence": recurrence_counts(clin, rec, test),
        "detectable_effects": detectable_effects(),
        "risk_score_correlations": risk_score_correlations(),
        "events_per_feature": events_per_feature(),
        "penalty_shrinkage": penalty_shrinkage(),
    }
    path_out = OUT / "descriptive_counts.json"
    path_out.write_text(json.dumps(out, indent=2) + "\n")
    for k in ("histology", "missing_values", "days_to_first_treatment",
              "cancer_specific_events", "recurrence"):
        print(k, json.dumps(out[k]))
    de = out["detectable_effects"]
    print("detectable Delta c:", ", ".join(f"{r['comparison']} ({r['test_events']} events) "
                                            f"{r['detectable_delta_c']:.4f}" for r in de["cancer_specific"]))
    print(f"recurrence: SE {de['recurrence']['bootstrap_se']:.5f}, detectable Delta c "
          f"{de['recurrence']['detectable_delta_c']:.4f} (with SE 0.047: "
          f"{de['recurrence']['detectable_delta_c_with_se_0_047']:.4f})")
    rc = out["risk_score_correlations"]
    for name in rc:
        print(f"risk-score correlation, {name}: {rc[name]['min']:.3f} to {rc[name]['max']:.3f}")
    e = out["events_per_feature"]
    print(f"events per feature {e['events_per_feature_min']:.2f} to {e['events_per_feature_max']:.2f}; "
          f"training events with a slide {e['wsi_fit_train_events_min']} to {e['wsi_fit_train_events_max']} "
          f"({e['events_per_component_min']:.2f} to {e['events_per_component_max']:.2f} per component)")
    s = out["penalty_shrinkage"]
    print(f"penalty 1 keeps {s['mean_share_kept']:.3f} of the coefficient "
          f"(first order {s['first_order_share']:.3f})")
    print(f"wrote {path_out.relative_to(RESULTS_DIR.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
