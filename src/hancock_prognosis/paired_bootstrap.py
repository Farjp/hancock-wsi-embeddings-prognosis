"""Paired bootstrap intervals with 10,000 resamples (Table 1; Notes S8 and S16).

The criterion for added prognostic value is a 95% CI of Delta c above zero in
at least two of the three seeds. This module computes those intervals with
B = 10,000 resamples per seed, with the same code and the same random-number
generators as the 500-resample intervals:

1. The four WSI comparisons (primary-tumor and lymph-node WSI; cancer-specific
   survival and recurrence), both designs, all test patients with the slide,
   from the per-patient test scores of wsi_comparisons.py. No model is fitted.
   "nested" is the main analysis and "main" our first analysis.
2. The same comparisons in node-negative (N0) and node-positive (N+) test
   patients (Note S16), from the same scores.
3. The Clin+Path model against the staging-only model, and against staging plus
   age and sex, for cancer-specific survival. The three Cox models are refitted
   with the functions of clinpath_vs_staging.py.

The run first repeats everything with B = 500 and compares it with the stored
500-resample results (1e-12 for 1 and 2, 1e-9 for 3). If any value differs,
nothing runs at 10,000. Each new bound also gets its distribution-free 95%
interval for the value it would take with unlimited resamples (Note S8).

Run after wsi_comparisons.py and clinpath_vs_staging.py.
Output: results/paired_bootstrap/paired_bootstrap.json
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import platform
import time
import warnings
from pathlib import Path
from statistics import mean

import numpy as np

warnings.filterwarnings("ignore")

from hancock_prognosis import clinpath_vs_staging as TB  # noqa: E402
from hancock_prognosis import wsi_comparisons as NS  # noqa: E402
from hancock_prognosis.paths import RESULTS_DIR  # noqa: E402

SI = NS.SI                                # complementarity.py
OUT = RESULTS_DIR / "paired_bootstrap"

SEEDS = (42, 7, 123)
CELLS = tuple(key for key, _modality, _target in NS.CELLS)   # css_pt, css_ln, rec_pt, rec_ln
DESIGNS = ("main", "nested")
GROUPS = ("N0", "N+")
KINDS = ("staging", "staging_demo")
B_STORED = 500
WSI_RNG = SI.BOOT_RNG_SEED + 200          # test_c_marginal's generator
SUBGROUP_RNG = dict(NS.SUBGROUP_RNG)      # N0: + 301, N+: + 302
STAGING_RNG = TB.BOOTSTRAP_RNG_SEED       # clinpath_vs_staging.main's generator
Z95 = 1.959963984540054

SCORES = RESULTS_DIR / "wsi_comparisons" / "scores_local.json"
NS_JSON = RESULTS_DIR / "wsi_comparisons" / "wsi_comparisons.json"
TB_JSON = RESULTS_DIR / "clinpath_vs_staging" / "clinpath_vs_staging.json"


# ------------------------------------------------------------------ inputs

def load_scores() -> dict:
    """cell -> design -> per-seed test ids, durations, events and both models' risk scores."""
    return json.loads(SCORES.read_text())


def versions() -> dict[str, str]:
    import lifelines
    import pandas
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "lifelines": lifelines.__version__, "scikit-learn": sklearn.__version__}


# ------------------------------------------------------------------ Monte Carlo error

def mc_interval(deltas: np.ndarray, q: float) -> tuple[float, float]:
    """Distribution-free 95% interval of the q-quantile of the bootstrap
    distribution: the order statistics at ranks n·q ± 1.96·√(n·q·(1 − q)),
    widened to whole ranks (floor, ceil) and kept within 1..n, where n is the
    number of usable resamples. A bound is within Monte Carlo error of a
    threshold when this interval contains the threshold."""
    x = np.sort(np.asarray(deltas, dtype=float))
    n = len(x)
    half = Z95 * math.sqrt(n * q * (1.0 - q))
    j = max(1, math.floor(n * q - half))
    k = min(n, math.ceil(n * q + half))
    return float(x[j - 1]), float(x[k - 1])


# ------------------------------------------------------------------ records

def _row(seed: int, n_test: int, n_events: int, deltas: np.ndarray, lo: float, hi: float,
         **point) -> dict:
    return {"seed": seed, "n_test": n_test, "n_events": n_events, **point,
            "lo": lo, "hi": hi, "n_boot": int(len(deltas)),
            "lo_mc95": list(mc_interval(deltas, 0.025)), "hi_mc95": list(mc_interval(deltas, 0.975))}


POINT_KEYS = ("c_clinical", "c_combined", "c_full", "c_thin", "delta_c")


def _record(rows500: list[dict], rowsB: list[dict], estimable: bool = True,
            reason: str | None = None) -> dict:
    """One record: per seed the point estimate, the bounds at 500 and at B, the
    usable resamples and the Monte Carlo intervals at B; then the counts and
    the range of the three seeds' intervals at 500 and at B."""
    per_seed = []
    for a, b in zip(rows500, rowsB, strict=True):
        if a["seed"] != b["seed"] or a.get("delta_c") != b.get("delta_c"):
            raise ValueError(f"the 500 and the B pass disagree at seed {a['seed']}")
        row = {"seed": a["seed"], "n_test": a["n_test"], "n_events": a["n_events"]}
        row.update({k: a[k] for k in POINT_KEYS if k in a})
        if "lo" in a:
            row.update({"lo_500": a["lo"], "hi_500": a["hi"], "lo": b["lo"], "hi": b["hi"],
                        "n_boot_500": a["n_boot"], "n_boot": b["n_boot"],
                        "lo_mc95": b["lo_mc95"], "hi_mc95": b["hi_mc95"]})
        else:
            row.update({k: None for k in ("delta_c", "lo_500", "hi_500", "lo", "hi", "n_boot_500",
                                          "n_boot", "lo_mc95", "hi_mc95")})
        per_seed.append(row)
    rec = {"per_seed": per_seed, "estimable": estimable, "reason": None if estimable else reason}
    if estimable:
        rec.update({
            "mean_delta_c": mean(r["delta_c"] for r in per_seed),
            "n_seeds_lo_above_zero_500": sum(r["lo_500"] > 0.0 for r in per_seed),
            "n_seeds_lo_above_zero": sum(r["lo"] > 0.0 for r in per_seed),
            "n_seeds_hi_below_zero_500": sum(r["hi_500"] < 0.0 for r in per_seed),
            "n_seeds_hi_below_zero": sum(r["hi"] < 0.0 for r in per_seed),
            "ci_envelope_lo_500": min(r["lo_500"] for r in per_seed),
            "ci_envelope_hi_500": max(r["hi_500"] for r in per_seed),
            "ci_envelope_lo": min(r["lo"] for r in per_seed),
            "ci_envelope_hi": max(r["hi"] for r in per_seed),
            "n_boot_min": min(r["n_boot"] for r in per_seed),
        })
    else:
        rec.update({k: None for k in ("mean_delta_c", "n_seeds_lo_above_zero_500", "n_seeds_lo_above_zero",
                                      "n_seeds_hi_below_zero_500", "n_seeds_hi_below_zero",
                                      "ci_envelope_lo_500", "ci_envelope_hi_500", "ci_envelope_lo",
                                      "ci_envelope_hi", "n_boot_min")})
    return rec


def _passes(B: int) -> list[int]:
    """The stored 500 first, then B (once if B is 500)."""
    return [B_STORED] if B == B_STORED else [B_STORED, B]


def _arrays(r: dict, mask: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """Durations, events and both risk scores as test_c_marginal and
    subgroup_result hand them to the bootstrap."""
    d = np.asarray(r["test_duration"], dtype=float)
    e = np.asarray(r["test_event"], dtype=int)
    ra = np.asarray(r["risk_baseline_te"], dtype=float)
    rb = np.asarray(r["risk_augmented_te"], dtype=float)
    if mask is None:
        return d, e, ra, rb
    return d[mask], e[mask], ra[mask], rb[mask]


# ------------------------------------------------------------------ 1. WSI, all test patients

def paired_records(scores: dict, B: int) -> dict:
    """cell -> design -> record on all test patients with the slide.

    As test_c_marginal: one default_rng(BOOT_RNG_SEED + 200) per comparison and
    design, advanced through the seeds 42, 7 and 123, and SI._paired_bootstrap_delta
    with B resamples (events and censored patients resampled separately; Δc = the
    model with WSI minus the Clin+Path model; bounds at the 2.5th and 97.5th
    percentiles)."""
    out: dict = {}
    for cell in (c for c in CELLS if c in scores):
        for design in DESIGNS:
            rows = {}
            for b in _passes(B):
                rng = np.random.default_rng(WSI_RNG)
                rows[b] = []
                for r in scores[cell][design]:
                    d, e, ra, rb = _arrays(r)
                    c_a, c_b, dc, lo, hi, deltas = SI._paired_bootstrap_delta(d, e, ra, rb, B=b, rng=rng)
                    rows[b].append(_row(r["seed"], len(d), int(e.sum()), deltas, lo, hi,
                                        c_clinical=c_a, c_combined=c_b, delta_c=dc))
            out.setdefault(cell, {})[design] = _record(rows[B_STORED], rows[B])
    return out


# ------------------------------------------------------------------ 2. WSI, by nodal group

def _subgroup_pass(records: list[dict], groups: dict[str, str], group: str, rng_seed: int,
                   B: int) -> tuple[list[dict], bool, str | None]:
    """NS.subgroup_result's loop with B as a parameter: its own generator,
    advanced only through the seeds that reach the bootstrap, and its skips."""
    rng = np.random.default_rng(rng_seed)
    rows, reason = [], None
    for r in records:
        mask = np.array([groups.get(p) == group for p in r["test_ids"]], dtype=bool)
        d, e, ra, rb = _arrays(r, mask)
        row = {"seed": r["seed"], "n_test": int(mask.sum()), "n_events": int(e.sum())}
        rows.append(row)
        if row["n_test"] == 0:
            reason = "no test patients"
            continue
        if row["n_events"] == 0:
            reason = "no test events"
            continue
        if row["n_events"] == row["n_test"]:
            reason = "no censored test patients"
            continue
        try:
            c_a, c_b, dc, lo, hi, deltas = SI._paired_bootstrap_delta(d, e, ra, rb, B=B, rng=rng)
        except ZeroDivisionError:  # lifelines: no admissible pair among these patients
            reason = "no comparable pair"
            continue
        row.update(_row(row["seed"], row["n_test"], row["n_events"], deltas, lo, hi,
                        c_clinical=c_a, c_combined=c_b, delta_c=dc))
    estimable = bool(rows) and all("delta_c" in row for row in rows)
    return rows, estimable, None if estimable else reason


def _subgroup_rec(records: list[dict], groups: dict[str, str], group: str, rng_seed: int,
                  B: int) -> dict:
    """One group's record at 500 and at B."""
    passes = {b: _subgroup_pass(records, groups, group, rng_seed, b) for b in _passes(B)}
    (rows500, est500, why500), (rowsB, estB, whyB) = passes[B_STORED], passes[B]
    if (est500, why500) != (estB, whyB):
        raise ValueError(f"group {group}: the skips differ between B = 500 and B = {B}")
    return _record(rows500, rowsB, est500, why500)


def subgroup_records(scores: dict, groups: dict[str, str], B: int) -> dict:
    """cell -> design -> group (N0, N+) -> record, each group on its own
    generator, default_rng(BOOT_RNG_SEED + 301) for N0 and + 302 for N+, new for
    each comparison, design and group, as wsi_comparisons.subgroup_result."""
    out: dict = {}
    for cell in (c for c in CELLS if c in scores):
        for design in DESIGNS:
            for group in GROUPS:
                out.setdefault(cell, {}).setdefault(design, {})[group] = _subgroup_rec(
                    scores[cell][design], groups, group, SUBGROUP_RNG[group], B)
    return out


# ------------------------------------------------------------------ 3. staging

@functools.lru_cache(maxsize=1)
def staging_fits() -> tuple[dict, ...]:
    """clinpath_vs_staging.main's fitting loop without its bootstrap: per seed,
    the test durations and events, and the test risk scores and concordance
    indexes of the full (Clin+Path), staging and staging_demo models."""
    fits = []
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
        y_tr, y_te = store.targets.loc[tr], store.targets.loc[te]
        d = np.asarray(y_te["duration"].values)
        e = np.asarray(y_te["event"].astype(int).values)
        risks, cs, ndims = {}, {}, {}
        for k in ("full",) + KINDS:
            cols = TB._select_columns(all_cols, k)
            r, nd = TB._fit_predict(df_tr, df_te, y_tr, cols)
            risks[k] = np.asarray(r)
            cs[k] = float(TB.concordance_index(d, -risks[k], e))
            ndims[k] = nd
        fits.append({"seed": seed, "n_test": len(te), "n_events": int(e.sum()),
                     "n_encoded_full": len(all_cols), "d": d, "e": e, "risks": risks,
                     "c": cs, "n_dims_fit": ndims})
    return tuple(fits)


def _tb_paired_bootstrap(d: np.ndarray, e: np.ndarray, risk_a: np.ndarray, risk_b: np.ndarray,
                         rng: np.random.Generator, B: int) -> np.ndarray:
    """clinpath_vs_staging._paired_bootstrap with B as a parameter, returning
    the deltas: the same resampling, line for line, and Δc = c_a − c_b."""
    ev, cn = np.where(e == 1)[0], np.where(e == 0)[0]
    deltas = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(ev, len(ev), replace=True),
                              rng.choice(cn, len(cn), replace=True)])
        try:
            ca = TB.concordance_index(d[idx], -risk_a[idx], e[idx])
            cb = TB.concordance_index(d[idx], -risk_b[idx], e[idx])
            deltas.append(ca - cb)
        except Exception:
            continue
    return np.asarray(deltas)


def staging_records(B: int) -> dict:
    """kind (staging, staging_demo) -> record of Δc = Clin+Path minus the
    smaller model. One default_rng(20260505) for all three seeds, staging before
    staging_demo in each seed, as clinpath_vs_staging.main."""
    fits = staging_fits()
    rows: dict = {}
    for b in _passes(B):
        rng = np.random.default_rng(STAGING_RNG)
        rows[b] = {k: [] for k in KINDS}
        for f in fits:
            for thin in KINDS:
                deltas = _tb_paired_bootstrap(f["d"], f["e"], f["risks"]["full"], f["risks"][thin], rng, b)
                lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
                rows[b][thin].append(_row(f["seed"], f["n_test"], f["n_events"], deltas, lo, hi,
                                          c_full=f["c"]["full"], c_thin=f["c"][thin],
                                          delta_c=f["c"]["full"] - f["c"][thin]))
    return {k: _record(rows[B_STORED][k], rows[B][k]) for k in KINDS}


# ------------------------------------------------------------------ reproduction

def _cmp(rows: list, part: str, cell: str, design: str, group: str, seed, field: str,
         expected, got, tol: float | None) -> None:
    if tol is None:
        ok, diff = expected == got, None
    else:
        ok = expected is not None and got is not None and abs(expected - got) <= tol
        diff = None if not ok and (expected is None or got is None) else abs(expected - got)
    rows.append({"part": part, "cell": cell, "design": design, "group": group, "seed": seed,
                 "field": field, "expected": expected, "got": got, "abs_diff": diff, "ok": bool(ok)})


def reproduction_check(wsi: dict, sub: dict, stg: dict) -> dict:
    """Every stored value against the B = 500 pass: the WSI bounds, Δc and both
    concordance indexes (1e-12), each nodal group's values, skips and reasons
    (1e-12), and the staging refit's concordance indexes, Δc and bounds (1e-9).
    A record that is missing counts as a mismatch."""
    rows: list = []
    stored = json.loads(NS_JSON.read_text())
    for cell in CELLS:
        for design in DESIGNS:
            st = stored["cells"][cell]["test_c"][design]["per_seed"]
            got = wsi.get(cell, {}).get(design)
            seeds_ok = got is not None and [r["seed"] for r in got["per_seed"]] == [s["seed"] for s in st]
            _cmp(rows, "wsi", cell, design, "all", None, "seeds", True, seeds_ok, None)
            if not seeds_ok:
                continue
            for s, g in zip(st, got["per_seed"]):
                for field, key in (("lo_500", "delta_ci_lo"), ("hi_500", "delta_ci_hi"), ("delta_c", "delta_c"),
                                   ("c_clinical", "c_clinical"), ("c_combined", "c_combined")):
                    _cmp(rows, "wsi", cell, design, "all", s["seed"], field, s[key], g[field], 1e-12)
                for field in ("n_test", "n_events"):
                    _cmp(rows, "wsi", cell, design, "all", s["seed"], field, s[field], g[field], None)
            for group in GROUPS:
                st_g = stored["cells"][cell]["subgroups"][design][group]
                g = sub.get(cell, {}).get(design, {}).get(group)
                seeds_ok = (g is not None and [r["seed"] for r in g["per_seed"]]
                            == [s["seed"] for s in st_g["per_seed"]])
                _cmp(rows, "subgroup", cell, design, group, None, "seeds", True, seeds_ok, None)
                if not seeds_ok:
                    continue
                _cmp(rows, "subgroup", cell, design, group, None, "estimable", st_g["estimable"],
                     g["estimable"], None)
                _cmp(rows, "subgroup", cell, design, group, None, "reason", st_g["reason"], g["reason"], None)
                for s, r in zip(st_g["per_seed"], g["per_seed"]):
                    for field in ("n_test", "n_events"):
                        _cmp(rows, "subgroup", cell, design, group, s["seed"], field, s[field], r[field], None)
                    if "delta_c" not in s:
                        _cmp(rows, "subgroup", cell, design, group, s["seed"], "skipped", True,
                             r["delta_c"] is None, None)
                        continue
                    for field, key in (("lo_500", "delta_ci_lo"), ("hi_500", "delta_ci_hi"),
                                       ("delta_c", "delta_c"), ("c_clinical", "c_clinical"),
                                       ("c_combined", "c_combined")):
                        _cmp(rows, "subgroup", cell, design, group, s["seed"], field, s[key], r[field], 1e-12)
                    _cmp(rows, "subgroup", cell, design, group, s["seed"], "n_boot_500", s["n_boot"],
                         r["n_boot_500"], None)
    tb = json.loads(TB_JSON.read_text())
    for kind in KINDS:
        got = stg.get(kind)
        seeds_ok = got is not None and [r["seed"] for r in got["per_seed"]] == [s["seed"] for s in tb["per_seed"]]
        _cmp(rows, "staging", "staging", kind, "all", None, "seeds", True, seeds_ok, None)
        if not seeds_ok:
            continue
        for s, g in zip(tb["per_seed"], got["per_seed"]):
            dd = s[f"delta_full_minus_{kind}"]
            for field, want in (("c_full", s["c"]["full"]), ("c_thin", s["c"][kind]), ("delta_c", dd["point"]),
                                ("lo_500", dd["ci_lo"]), ("hi_500", dd["ci_hi"])):
                _cmp(rows, "staging", "staging", kind, "all", s["seed"], field, want, g[field], 1e-9)
            for field in ("n_test", "n_events"):
                _cmp(rows, "staging", "staging", kind, "all", s["seed"], field, s[field], g[field], None)
    bad = [r for r in rows if not r["ok"]]
    worst = {part: max((r["abs_diff"] or 0.0 for r in rows if r["part"] == part and r["abs_diff"] is not None),
                       default=0.0) for part in ("wsi", "subgroup", "staging")}
    return {"ok": not bad, "n_values": len(rows), "n_mismatch": len(bad), "max_abs_diff": worst,
            "rows": rows}


def _cells(wsi: dict, sub: dict) -> dict:
    """cell -> design -> group (all, N0, N+) -> record."""
    return {cell: {design: {"all": wsi[cell][design], **sub[cell][design]} for design in DESIGNS}
            for cell in CELLS}


def _log_counts(cells: dict, staging: dict, B: int) -> None:
    for cell in CELLS:
        for design in DESIGNS:
            for group, rec in cells[cell][design].items():
                if not rec["estimable"]:
                    print(f"  {cell:<7}{design:<7}{group:<4} not estimable ({rec['reason']})")
                    continue
                print(f"  {cell:<7}{design:<7}{group:<4} seeds above 0: {rec['n_seeds_lo_above_zero_500']} at 500,"
                      f" {rec['n_seeds_lo_above_zero']} at {B}; below 0: {rec['n_seeds_hi_below_zero_500']},"
                      f" {rec['n_seeds_hi_below_zero']}; fewest usable resamples {rec['n_boot_min']}")
    for kind, rec in staging.items():
        print(f"  {kind:<18} seeds above 0: {rec['n_seeds_lo_above_zero_500']} at 500,"
              f" {rec['n_seeds_lo_above_zero']} at {B}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--B", type=int, default=10000, help="resamples per interval (default 10,000)")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder")
    ap.add_argument("--reproduce-only", action="store_true", help="stop after the B = 500 reproduction")
    args = ap.parse_args(argv)
    t0 = time.time()
    scores, groups = load_scores(), NS.pn_groups()

    print(f"\nreproduction at B = {B_STORED}")
    w5, s5, g5 = paired_records(scores, B_STORED), subgroup_records(scores, groups, B_STORED), staging_records(B_STORED)
    rep = reproduction_check(w5, s5, g5)
    print(f"  {rep['n_values'] - rep['n_mismatch']} of {rep['n_values']} stored values reproduced;"
          f" largest difference {rep['max_abs_diff']}")
    payload = {"B": args.B, "versions": versions(),
               "reproduction_ok": rep["ok"],
               "reproduction": {k: rep[k] for k in ("n_values", "n_mismatch", "max_abs_diff")}
               | {"mismatches": [r for r in rep["rows"] if not r["ok"]]}}
    if not rep["ok"]:
        for r in payload["reproduction"]["mismatches"][:20]:
            print("  DIFFERS:", r)
        payload.update({"B": B_STORED, "cells": _cells(w5, s5), "staging": g5})
        status = "STOP: the reproduction failed; nothing ran at B > 500"
    elif args.reproduce_only:
        payload.update({"B": B_STORED, "cells": _cells(w5, s5), "staging": g5})
        status = "reproduction only"
    else:
        print(f"\nrecheck at B = {args.B}")
        wB, sB, gB = (paired_records(scores, args.B), subgroup_records(scores, groups, args.B),
                      staging_records(args.B))
        payload.update({"cells": _cells(wB, sB), "staging": gB})
        _log_counts(payload["cells"], payload["staging"], args.B)
        status = "done"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "paired_bootstrap.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(f"\n{status}: wrote {args.out / 'paired_bootstrap.json'} ({time.time() - t0:.0f} s)")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
