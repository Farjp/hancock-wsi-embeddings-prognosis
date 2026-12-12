"""Cancer-specific survival counted from surgery (Note S15, "Endpoint construction").

Cancer-specific survival is counted from diagnosis, and only the Clin+Path
model holds the days from diagnosis to first treatment. This module refits the
three Cox models of the staging comparison (Clin+Path, staging-only, staging
plus age and sex) in two ways, with no WSI model:

1. From surgery: duration = (days_to_last_information - days_to_first_treatment)
   / 30.4375 months; events unchanged. Every first treatment in HANCOCK is
   surgery. Per seed: the three concordance indexes and the paired Delta c of
   the Clin+Path model over each smaller model, with its 95% CI at B resamples.
2. From diagnosis without the wait: the Clin+Path model without the
   days_to_first_treatment column. Per seed: its concordance index.

Everything else is clinpath_vs_staging.py's fitting loop and its bootstrap, as
paired_bootstrap.py runs them (one default_rng(20260505) for all three seeds,
staging before staging_demo in each seed).

Reproduction first: with time from diagnosis and the wait kept, the concordance
indexes must equal clinpath_vs_staging.json to 1e-9, and the bounds must equal
the stored ones to 1e-12 (clinpath_vs_staging.json at B = 500,
paired_bootstrap.json at B = 10,000). If any differs, nothing else runs.

Run after paired_bootstrap.py.
Output: results/time_origin/time_origin.json
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
import warnings
from pathlib import Path
from statistics import mean, median

import numpy as np

warnings.filterwarnings("ignore")

from hancock_prognosis import paired_bootstrap as BR  # noqa: E402
from hancock_prognosis.paths import DATA_DIR, RESULTS_DIR  # noqa: E402
TB = BR.TB                                      # clinpath_vs_staging.py

OUT = RESULTS_DIR / "time_origin"
KINDS = BR.KINDS                                # ("staging", "staging_demo")
WAIT = "days_to_first_treatment"
MONTH = 30.4375                                 # preprocessing.py's days-to-months divisor
ORIGINS = ("diagnosis", "surgery")

CLINICAL = DATA_DIR / "StructuredData" / "clinical_data.json"
TB_JSON = RESULTS_DIR / "clinpath_vs_staging" / "clinpath_vs_staging.json"
BR_JSON = RESULTS_DIR / "paired_bootstrap" / "paired_bootstrap.json"

C_TOL, BOUND_TOL = 1e-9, 1e-12


# ------------------------------------------------------------------ data

@functools.lru_cache(maxsize=1)
def _clinical() -> dict[str, dict]:
    rows = json.loads(CLINICAL.read_text())
    return {str(r["patient_id"]).zfill(3): r for r in rows}


def surgery_months(pid: str) -> float:
    r = _clinical()[pid]
    return (float(r["days_to_last_information"]) - float(r["days_to_first_treatment"])) / MONTH


# ------------------------------------------------------------------ fits

@functools.lru_cache(maxsize=None)
def fits(origin: str, drop_wait: bool) -> tuple[dict, ...]:
    """paired_bootstrap.staging_fits() with two changes: for origin "surgery"
    the training and test durations become (T - wait) / 30.4375, matched by
    patient ID; with drop_wait the full model's columns lose the wait. Per seed:
    the patients, durations and events of both parts, the test risk scores,
    concordance indexes, columns and fitted dimensions of the three models."""
    if origin not in ORIGINS:
        raise ValueError(origin)
    out = []
    for seed in TB.SEEDS:
        cfg = TB.load_config("css")
        train_ids, _v, test_ids = TB.get_splits(
            cfg.paths.split_file, val_fraction=cfg.model.val_fraction, val_seed=seed)
        store, _ = TB._build_store(list(train_ids))
        df = store.clinicopathological_features
        all_cols = list(df.columns)
        tr = [p for p in train_ids if p in df.index and p in store.targets.index]
        te = [p for p in test_ids if p in df.index and p in store.targets.index]
        df_tr, df_te = df.loc[tr], df.loc[te]
        y_tr, y_te = store.targets.loc[tr].copy(), store.targets.loc[te].copy()
        if origin == "surgery":
            y_tr["duration"] = [surgery_months(p) for p in tr]
            y_te["duration"] = [surgery_months(p) for p in te]
        d = np.asarray(y_te["duration"].values, dtype=float)
        e = np.asarray(y_te["event"].astype(int).values)
        risks, cs, ndims, cols = {}, {}, {}, {}
        for k in ("full",) + KINDS:
            c = TB._select_columns(all_cols, k)
            if drop_wait and k == "full":
                c = [x for x in c if x != WAIT]
            r, nd = TB._fit_predict(df_tr, df_te, y_tr, c)
            risks[k] = np.asarray(r)
            cs[k] = float(TB.concordance_index(d, -risks[k], e))
            ndims[k], cols[k] = nd, c
        out.append({"seed": seed, "n_test": len(te), "n_events": int(e.sum()),
                    "n_fit": len(tr), "n_fit_events": int(y_tr["event"].astype(int).sum()),
                    "ids_train": tuple(tr), "ids_test": tuple(te),
                    "d_train": np.asarray(y_tr["duration"].values, dtype=float),
                    "e_train": np.asarray(y_tr["event"].astype(int).values),
                    "d_test": d, "e_test": e, "d": d, "e": e,
                    "risks": risks, "c": cs, "cols": cols, "n_dims_fit": ndims})
    return tuple(out)


def records(fts: tuple[dict, ...], B: int) -> dict:
    """kind -> per seed c_full, c_thin, delta_c, lo, hi, n_boot (and the Monte
    Carlo intervals of the bounds), then the means, the seeds whose lo lies above
    zero and the range of the three CIs. One default_rng(20260505) across the
    seeds, staging before staging_demo in each seed."""
    rng = np.random.default_rng(BR.STAGING_RNG)
    rows: dict = {k: [] for k in KINDS}
    for f in fts:
        for thin in KINDS:
            deltas = BR._tb_paired_bootstrap(f["d"], f["e"], f["risks"]["full"], f["risks"][thin], rng, B)
            lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
            rows[thin].append({
                "seed": f["seed"], "n_test": f["n_test"], "n_events": f["n_events"],
                "c_full": f["c"]["full"], "c_thin": f["c"][thin],
                "delta_c": f["c"]["full"] - f["c"][thin], "lo": lo, "hi": hi, "n_boot": int(len(deltas)),
                "lo_mc95": list(BR.mc_interval(deltas, 0.025)), "hi_mc95": list(BR.mc_interval(deltas, 0.975))})
    out = {}
    for k, ps in rows.items():
        out[k] = {"per_seed": ps,
                  "mean_c_full": mean(r["c_full"] for r in ps),
                  "mean_c_thin": mean(r["c_thin"] for r in ps),
                  "mean_delta_c": mean(r["delta_c"] for r in ps),
                  "n_seeds_lo_above_zero": sum(r["lo"] > 0.0 for r in ps),
                  "seeds_lo_above_zero": [r["seed"] for r in ps if r["lo"] > 0.0],
                  "n_seeds_hi_below_zero": sum(r["hi"] < 0.0 for r in ps),
                  "ci_envelope_lo": min(r["lo"] for r in ps),
                  "ci_envelope_hi": max(r["hi"] for r in ps),
                  "n_boot_min": min(r["n_boot"] for r in ps)}
    return out


# ------------------------------------------------------------------ descriptions

@functools.lru_cache(maxsize=1)
def durations() -> dict:
    """The waits and the durations from surgery over all 763 patients; events
    from the fitted store's cancer-specific target (seed 42's fit, which holds
    all 763 targets)."""
    cfg = TB.load_config("css")
    train_ids, _v, _t = TB.get_splits(cfg.paths.split_file, val_fraction=cfg.model.val_fraction,
                                      val_seed=TB.SEEDS[0])
    store, _ = TB._build_store(list(train_ids))
    ev = store.targets["event"].astype(int)
    cl = _clinical()
    pids = sorted(store.targets.index)
    wait = {p: float(cl[p]["days_to_first_treatment"]) for p in pids}
    T = {p: float(cl[p]["days_to_last_information"]) for p in pids}
    surg = {p: T[p] - wait[p] for p in pids}
    deaths = [p for p in pids if int(ev[p]) == 1]
    return {
        "n_patients": len(pids),
        "n_events": len(deaths),
        "wait_days_median": median(wait.values()),
        "wait_days_max": max(wait.values()),
        "n_wait_zero": sum(w == 0 for w in wait.values()),
        "n_surgery_duration_negative": sum(s < 0 for s in surg.values()),
        "n_zero_all": sum(s == 0 for s in surg.values()),
        "min_event_days_from_surgery": min(surg[p] for p in deaths),
    }


# ------------------------------------------------------------------ reproduction

def reproduction(B: int) -> tuple[bool, list[dict]]:
    """Time from diagnosis, wait kept: c against clinpath_vs_staging.json
    (1e-9) and the bounds against the stored bounds at the same B (1e-12)."""
    if B not in (500, 10000):
        raise ValueError("B must be 500 or 10000: only these have stored bounds")
    tb = json.loads(TB_JSON.read_text())["per_seed"]
    fts = fits("diagnosis", False)
    rows = []
    for f, s in zip(fts, tb, strict=True):
        for k in ("full",) + KINDS:
            rows.append({"what": f"c {k}", "seed": f["seed"], "new": f["c"][k], "stored": s["c"][k],
                         "source": "clinpath_vs_staging.json", "tol": C_TOL})
    rec = records(fts, B)
    if B == 500:
        stored = {k: [(s[f"delta_full_minus_{k}"]["ci_lo"], s[f"delta_full_minus_{k}"]["ci_hi"]) for s in tb]
                  for k in KINDS}
        src = "clinpath_vs_staging.json"
    else:
        br = json.loads(BR_JSON.read_text())["staging"]
        stored = {k: [(r["lo"], r["hi"]) for r in br[k]["per_seed"]] for k in KINDS}
        src = "paired_bootstrap.json"
    for k in KINDS:
        for r, (lo, hi) in zip(rec[k]["per_seed"], stored[k], strict=True):
            rows.append({"what": f"{k} lo", "seed": r["seed"], "new": r["lo"], "stored": lo, "source": src,
                         "tol": BOUND_TOL})
            rows.append({"what": f"{k} hi", "seed": r["seed"], "new": r["hi"], "stored": hi, "source": src,
                         "tol": BOUND_TOL})
    for r in rows:
        r["ok"] = abs(r["new"] - r["stored"]) <= r["tol"]
    return all(r["ok"] for r in rows), rows


# ------------------------------------------------------------------ main

def _strip(fts: tuple[dict, ...]) -> list[dict]:
    return [{"seed": f["seed"], "n_fit": f["n_fit"], "n_fit_events": f["n_fit_events"], "n_test": f["n_test"],
             "n_events": f["n_events"], "c": f["c"], "n_dims_fit": f["n_dims_fit"],
             "n_cols": {k: len(v) for k, v in f["cols"].items()}} for f in fts]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    print(f"B = {a.B}")
    ok, rep = reproduction(a.B)
    for r in rep:
        print(f"  repro {r['what']:<16} seed {r['seed']:>3}: {r['new']:.12f} vs {r['stored']:.12f} "
              f"{'ok' if r['ok'] else 'DIFF'}")
    payload = {"B": a.B, "versions": BR.versions(),
               "reproduction_ok": ok, "reproduction": rep, "durations": None, "surgery": None,
               "diagnosis_no_wait": None}
    a.out.mkdir(parents=True, exist_ok=True)
    if ok:
        payload["durations"] = durations()
        surg = fits("surgery", False)
        payload["surgery"] = {"fits": _strip(surg), "records": records(surg, a.B)}
        nw = fits("diagnosis", True)
        payload["diagnosis_no_wait"] = {
            "fits": _strip(nw),
            "c_full_per_seed": [f["c"]["full"] for f in nw],
            "mean_c_full": mean(f["c"]["full"] for f in nw),
            "c_staging_per_seed": [f["c"]["staging"] for f in nw],
            "mean_c_staging": mean(f["c"]["staging"] for f in nw)}
    (a.out / "time_origin.json").write_text(json.dumps(payload, indent=2))
    if not ok:
        print("STOP: reproduction failed; nothing else ran.")
        return 1
    for k in KINDS:
        r = payload["surgery"]["records"][k]
        for s in r["per_seed"]:
            print(f"  surgery {k:<13} seed {s['seed']:>3}: c_full {s['c_full']:.4f} c_thin {s['c_thin']:.4f} "
                  f"dc {s['delta_c']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}] n_boot {s['n_boot']}")
        print(f"  surgery {k}: mean dc {r['mean_delta_c']:+.4f}, lo > 0 in {r['n_seeds_lo_above_zero']} of 3")
    print(f"  diagnosis without the wait: c_full {payload['diagnosis_no_wait']['c_full_per_seed']} "
          f"mean {payload['diagnosis_no_wait']['mean_c_full']:.4f}")
    print(f"wrote {a.out / 'time_origin.json'} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
