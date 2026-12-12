"""R^2 of the first analysis in all patients with each slide type
(cancer-specific survival).

Tables S1 (the observed martingale R^2 against 1,000 R^2 values from shuffled
features) and S2 (R^2 in the training, validation and test patients), for
lymph-node WSI in all 369 patients with a lymph-node slide, primary-tumor WSI
in all 701 patients with a primary-tumor slide, and blood biomarkers in all
patients. The functions are those of permutation_tests and r2_by_fold.

The same code also reruns both tables in the 323 patients with both slide
types, as stored by permutation_tests and r2_by_fold, and checks that the
stored values are reproduced.

For every slide row it repeats the shuffling of Table S1 with 20 other shuffle
orders (shuffle_orders, a loop over the helpers of permutation_tests), to show
the random error of p. In Note S1, p is the mean over the 21 orders; the 95th
percentile is that of the first order.

Checks (all must pass for the new values to count):
  - every stored Table S1 and S2 series has a reproduction run, and blood (all
    patients) and both slide types in the 323 reproduce the stored values;
  - each new test-patient R^2 equals the main-analysis R^2 of the WSI
    comparisons (results/wsi_comparisons/wsi_comparisons.json) for the same
    cohort and seed;
  - in every run, the observed R^2 of Table S1 equals the test R^2 of Table S2;
  - the first of the repeated shuffle orders equals the p, 95th percentile and
    generator seed of Table S1.

Run permutation_tests, r2_by_fold and wsi_comparisons first.
Paper: Notes S1 and S2, Tables S1 and S2.
Output: results/r2_all_patients/r2_all_patients.json and null_r2_lists.json
"""
from __future__ import annotations

import hashlib
import json
import warnings
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from hancock_prognosis.paths import REPO_ROOT, RESULTS_DIR, load_config, results_dir
from hancock_prognosis.supplement import permutation_tests as PN  # noqa: E402
from hancock_prognosis.supplement import r2_by_fold as VFG  # noqa: E402

warnings.filterwarnings("ignore")

OUT = results_dir("r2_all_patients")
NS_JSON = RESULTS_DIR / "wsi_comparisons" / "wsi_comparisons.json"
STORED_S1 = PN.OUT_DIR / "permutation_tests.json"
STORED_S2 = VFG.OUT_DIR / "r2_by_fold.json"
MATCHED_SPLIT = PN.MATCHED_SPLIT                # the 323 patients with both slide types
FULL_SPLIT = PN.FULL_SPLIT
SEEDS = PN.SEEDS
TOL = 1e-6


def wsi_design(modality: str, seed: int, split_file: Path) -> dict:
    """Clinical, WSI and outcome data for the training, validation and test
    patients who have the slide, cancer-specific survival.

    The body of _wsi_design in permutation_tests.py and r2_by_fold.py, with the
    split file as an argument.
    """
    cfg = load_config("css")
    train_ids, val_ids, test_ids = PN.get_splits(
        str(split_file), val_fraction=cfg.model.val_fraction, val_seed=seed,
    )
    store = PN.build_feature_store(
        cfg.paths, train_ids=list(train_ids),
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk,
        target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=(modality == "lymphnode"),
        use_wsi_primary_tumor=(modality == "primary_tumor"),
        use_clinicopath=True, wsi_aggregation="mean", tma_only=False,
    )
    wsi_df = store.wsi_lymphnode if modality == "lymphnode" else store.wsi_primary_tumor
    clin_df = store.clinicopathological_features

    def ids_in(ids):
        return [pid for pid in ids
                if pid in clin_df.index and pid in wsi_df.index and pid in store.targets.index]

    out = {}
    for s, ids in (("tr", train_ids), ("va", val_ids), ("te", test_ids)):
        keep = ids_in(ids)
        out[f"clinical_X_{s}"] = clin_df.loc[keep]
        out[f"modality_X_{s}"] = wsi_df.loc[keep]
        out[f"y_{s}"] = store.targets.loc[keep]
    return out


# ------------------------------------------------------------------ checks

def compare_records(stored: list[dict], new: list[dict], close: tuple = (),
                    exact: tuple = (), tol: float = TOL) -> list[dict]:
    """One row per seed and field: `close` fields must agree within tol, `exact`
    fields exactly. A seed present in only one of the two lists fails."""
    new_by = {r["seed"]: r for r in new}
    stored_seeds = [r["seed"] for r in stored]
    rows = []
    for ref in stored:
        got = new_by.get(ref["seed"])
        if got is None:
            rows.append({"seed": ref["seed"], "field": "record", "stored": "present",
                         "new": None, "ok": False})
            continue
        for f in close:
            rows.append({"seed": ref["seed"], "field": f, "stored": ref[f], "new": got[f],
                         "ok": abs(got[f] - ref[f]) <= tol})
        for f in exact:
            rows.append({"seed": ref["seed"], "field": f, "stored": ref[f], "new": got[f],
                         "ok": got[f] == ref[f]})
    for got in new:
        if got["seed"] not in stored_seeds:
            rows.append({"seed": got["seed"], "field": "record", "stored": None,
                         "new": "present", "ok": False})
    return rows


def wsi_comparisons_rows(new_s1: list[dict], ns: dict, cell: str, tol: float = TOL) -> list[dict]:
    """New observed R² and test counts against the main analysis of the WSI
    comparisons for the same cohort (cell "css_ln" or "css_pt")."""
    ref = [{"seed": r["seed"], "observed_r2": r["martingale_r2"],
            "n_test": r["n_test"], "n_events": r["n_events"]}
           for r in ns["cells"][cell]["test_c"]["main"]["per_seed"]]
    return compare_records(ref, new_s1, close=("observed_r2",),
                           exact=("n_test", "n_events"), tol=tol)


def consistency_rows(s1: list[dict], s2: list[dict], tol: float = TOL) -> list[dict]:
    """Table S1's observed R² and test counts against Table S2's test R² and
    test counts for the same run: the two modules compute the same quantity."""
    as_s1 = [{"seed": r["seed"], "observed_r2": r["r2_test"],
              "n_test": r["n_test"], "n_events": r["n_events_te"]} for r in s2]
    return compare_records(s1, as_s1, close=("observed_r2",),
                           exact=("n_test", "n_events"), tol=tol)


def coverage_rows(stored_s1: dict, stored_s2: dict, runs: dict) -> list[dict]:
    """One row per stored series of each table; it fails unless a reproduction
    run of that series (not a new run) exists."""
    reproduced = {NAME[r["modality"]] for r in runs.values() if not r["new"]}
    rows = []
    for table, stored in (("Table S1", stored_s1), ("Table S2", stored_s2)):
        for name in stored:
            ok = name in reproduced
            rows.append({"check": "coverage", "what": f"{table}, {name}", "seed": None,
                         "field": "series", "stored": "present",
                         "new": "reproduced" if ok else None, "ok": ok})
    return rows


# ------------------------------------------------------------------ shuffle orders

# run_permutation_null's own offsets (a local dict there): its generator seed is
# PERM_BASE_SEED + offset * 100,000 + seed index * 10,000.
MODALITY_OFFSET = {"LN WSI": 0, "Blood": 1, "PT WSI": 2}
SHUFFLE_ORDERS = 20


def perm_seed(name: str, seed: int) -> int:
    """The generator seed run_permutation_null uses for this series and seed."""
    return PN.PERM_BASE_SEED + MODALITY_OFFSET[name] * 100_000 + SEEDS.index(seed) * 10_000


def shuffle_orders(design: dict, name: str, seed: int, k: int = SHUFFLE_ORDERS,
                   b_perm: int = PN.B_PERM) -> list[dict]:
    """Table S1's shuffle test on one design, repeated with k more shuffle orders.

    Order 0 uses run_permutation_null's own generator seed, so it reproduces that
    function's p and 95th percentile; order j uses that seed + j. The steps are
    run_permutation_null's, through the same helpers; the Cox model and the
    principal components are fitted once.
    """
    y_tr, y_te = design["y_tr"], design["y_te"]
    c_cols, c_sc = PN._filter_train_only(design["clinical_X_tr"])
    xc_tr = c_sc.transform(design["clinical_X_tr"][c_cols].values)
    xc_te = c_sc.transform(design["clinical_X_te"][c_cols].values)
    cph = PN._fit_cox(PN._to_cox_df(xc_tr, y_tr, c_cols), PN.COX_PENALIZER_PLAIN)
    m_tr = PN._martingale_residuals(cph, xc_tr, c_cols, y_tr)
    m_te = PN._martingale_residuals(cph, xc_te, c_cols, y_te)
    w_cols, w_sc = PN._filter_train_only(design["modality_X_tr"])
    xw_tr, xw_te, _ = PN._pca_pair(w_sc.transform(design["modality_X_tr"][w_cols].values),
                                   w_sc.transform(design["modality_X_te"][w_cols].values),
                                   k=PN.PCA_K)
    observed = PN._r2_ridge(xw_tr, m_tr, xw_te, m_te)
    out = []
    for j in range(k + 1):
        rng = np.random.default_rng(perm_seed(name, seed) + j)
        null = np.array([PN._r2_ridge(xw_tr[rng.permutation(len(xw_tr))], m_tr, xw_te, m_te)
                         for _ in range(b_perm)])
        p95 = float(np.percentile(null, 95))
        out.append({"order": j, "rng_seed": perm_seed(name, seed) + j,
                    "p_value": float(np.mean(null >= observed)), "null_r2_p95": p95,
                    "above_p95": bool(observed > p95)})
    return out


# ------------------------------------------------------------------ run

# The series names that run_permutation_null derives its shuffling seed from.
NAME = {"lymphnode": "LN WSI", "primary_tumor": "PT WSI", "blood": "Blood"}
NS_CELL = {"lymphnode": "css_ln", "primary_tumor": "css_pt"}
REPRO_S1 = dict(close=("observed_r2", "null_r2_mean", "null_r2_std", "null_r2_p95"),
                exact=("p_value", "n_train", "n_test", "n_events", "b_perm", "perm_rng_seed"))
REPRO_S2 = dict(close=("r2_train", "r2_val", "r2_test"),
                exact=("n_train", "n_val", "n_test", "n_events_tr", "n_events_va", "n_events_te"))


def run_wsi(modality: str, split_file: Path, orders: int = 0) -> dict:
    """Tables S1 and S2 for one slide type in one split, all seeds; with orders > 0,
    also the shuffle test repeated with that many other shuffle orders."""
    s1, s2, sizes, shuffles = [], [], set(), []
    for seed in SEEDS:
        d = wsi_design(modality, seed, split_file)
        sizes.add(sum(len(d[f"y_{s}"]) for s in ("tr", "va", "te")))
        s1.append(PN.run_permutation_null(NAME[modality], d, seed))
        s2.append(VFG.compute_fold_gate(NAME[modality], d, seed))
        if orders:
            shuffles.append({"seed": seed,
                             "per_order": shuffle_orders(d, NAME[modality], seed, k=orders)})
        print(f"  {NAME[modality]} seed {seed}: R² {s1[-1]['observed_r2']:+.4f}, "
              f"p {s1[-1]['p_value']:.3f}", flush=True)
    if len(sizes) != 1:
        raise ValueError(f"{modality}: the number of patients differs between seeds: {sizes}")
    out = {"modality": modality, "patients": sizes.pop(), "s1": s1, "s2": s2}
    if orders:
        out["shuffles"] = shuffles
    return out


def summarize_orders(shuffles: list[dict]) -> list[dict]:
    """Per seed: the range of p over the other orders (order 0 left out) and how many
    of them put the observed R² above their 95th percentile."""
    out = []
    for s in shuffles:
        others = [o for o in s["per_order"] if o["order"] > 0]
        out.append({"seed": s["seed"], "orders": len(others),
                    "p_min": min(o["p_value"] for o in others),
                    "p_max": max(o["p_value"] for o in others),
                    "n_above": sum(o["above_p95"] for o in others),
                    "p_mean_all": mean(o["p_value"] for o in s["per_order"]),
                    "per_order": s["per_order"]})
    return out


def shuffle_order_rows(s1: list[dict], shuffles: list[dict], tol: float = TOL) -> list[dict]:
    """Order 0 of the repeated shuffling against Table S1's own p, 95th percentile
    and generator seed."""
    first = [{"seed": s["seed"], "p_value": o["p_value"], "null_r2_p95": o["null_r2_p95"],
              "perm_rng_seed": o["rng_seed"]}
             for s in shuffles for o in s["per_order"] if o["order"] == 0]
    return compare_records(s1, first, close=("null_r2_p95",),
                           exact=("p_value", "perm_rng_seed"), tol=tol)


def split_sizes(split_file: Path, val_fraction: float) -> dict:
    """Training, validation and test patients of a split file, the same in every seed."""
    sizes = set()
    for seed in SEEDS:
        tr, va, te = PN.get_splits(str(split_file), val_fraction=val_fraction, val_seed=seed)
        sizes.add((len(tr) + len(va), len(va), len(te)))
    if len(sizes) != 1:
        raise ValueError(f"split sizes differ between seeds: {sizes}")
    training, validation, test = sizes.pop()
    return {"training": training, "validation": validation, "test": test}


def file_record(path: Path) -> dict:
    return {"path": str(path.relative_to(REPO_ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run_blood() -> dict:
    """Tables S1 and S2 for blood, through the getters of permutation_tests and r2_by_fold."""
    blood_wide = PN.aggregate_nearest_day0(PN.load_blood_long(PN.BLOOD_PATH))
    cohort_ids = sorted({p for ids in PN.load_split_file(str(FULL_SPLIT)).values() for p in ids})
    s1 = [PN.run_permutation_null("Blood", PN._blood_design(blood_wide, cohort_ids, s), s)
          for s in SEEDS]
    s2 = [VFG.compute_fold_gate("Blood", VFG._blood_design(blood_wide, cohort_ids, s), s)
          for s in SEEDS]
    print("  Blood: R² " + ", ".join(f"{r['observed_r2']:+.4f}" for r in s1), flush=True)
    measured = set(blood_wide.dropna(how="all").index.astype(str))
    return {"modality": "blood", "patients": s2[0]["n_train"] + s2[0]["n_val"] + s2[0]["n_test"],
            "n_without_values": sum(str(p) not in measured for p in cohort_ids),
            "s1": s1, "s2": s2}


def _label(rows: list[dict], check: str, what: str) -> list[dict]:
    return [{"check": check, "what": what, **r} for r in rows]


def main() -> int:
    stored_s1 = json.loads(STORED_S1.read_text())["results"]
    stored_s2 = json.loads(STORED_S2.read_text())["results"]
    ns = json.loads(NS_JSON.read_text())

    runs: dict[str, dict] = {}
    print("Reproduction (323 patients with both slides; blood in all patients)")
    for modality in ("lymphnode", "primary_tumor"):
        runs[f"{NAME[modality]}, 323"] = {
            **run_wsi(modality, MATCHED_SPLIT, orders=SHUFFLE_ORDERS), "new": False}
    blood = run_blood()
    runs[f"Blood, {blood['patients']}"] = {**blood, "new": False}
    print(f"New: all patients with each slide type, with {SHUFFLE_ORDERS} other shuffle orders")
    for modality in ("lymphnode", "primary_tumor"):
        r = run_wsi(modality, FULL_SPLIT, orders=SHUFFLE_ORDERS)
        runs[f"{NAME[modality]}, {r['patients']}"] = {**r, "new": True}

    checks: list[dict] = coverage_rows(stored_s1, stored_s2, runs)
    shuffles: dict[str, list[dict]] = {}
    for key, run in runs.items():
        name = NAME[run["modality"]]
        if "shuffles" in run:
            checks += _label(shuffle_order_rows(run["s1"], run["shuffles"]), "shuffle_order", key)
            shuffles[key] = summarize_orders(run.pop("shuffles"))
        if run["new"]:
            checks += _label(wsi_comparisons_rows(run["s1"], ns, NS_CELL[run["modality"]]),
                             "wsi_comparisons", key)
        else:
            checks += _label(compare_records(stored_s1[name], run["s1"], **REPRO_S1),
                             "reproduction", f"{key}, Table S1")
            checks += _label(compare_records(stored_s2[name], run["s2"], **REPRO_S2),
                             "reproduction", f"{key}, Table S2")
        checks += _label(consistency_rows(run["s1"], run["s2"]), "consistency", key)
    ok = all(r["ok"] for r in checks)

    null_lists = {}
    for key, run in runs.items():
        lists = {str(r["seed"]): r.pop("null_r2_list") for r in run["s1"]}
        if run["new"]:
            null_lists[key] = lists
    val_fraction = load_config("css").model.val_fraction
    payload = {
        "design": "Tables S1 and S2 rerun in all patients with each slide type, with the "
                  "functions of permutation_tests and r2_by_fold. The 20 other shuffle orders "
                  "(shuffle_orders) show the random error of p; the values of Table S1 use the "
                  "first order.",
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "outcome": "cancer-specific survival",
        "inputs": {"stored_table_s1": file_record(STORED_S1),
                   "stored_table_s2": file_record(STORED_S2),
                   "split_323": file_record(MATCHED_SPLIT),
                   "split_full": file_record(FULL_SPLIT),
                   "wsi_comparisons": {**file_record(NS_JSON), "run_at": ns.get("run_at")}},
        "b_perm": PN.B_PERM, "seeds": SEEDS, "pca_k": PN.PCA_K,
        "ridge_alpha": VFG.RIDGE_ALPHA, "cox_penalizer": PN.COX_PENALIZER_PLAIN,
        "r2_threshold": VFG.R2_GATE_THRESH, "val_fraction": val_fraction,
        "split": split_sizes(FULL_SPLIT, val_fraction),
        "tol": TOL, "runs": runs, "shuffle_orders": shuffles, "checks": checks, "checks_ok": ok,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r2_all_patients.json").write_text(json.dumps(payload, indent=2))
    (OUT / "null_r2_lists.json").write_text(json.dumps(null_lists))
    n_bad = sum(not r["ok"] for r in checks)
    print(f"{len(checks) - n_bad} of {len(checks)} checks agree"
          + ("" if ok else f"; {n_bad} FAILED") + f". Out: {OUT}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
