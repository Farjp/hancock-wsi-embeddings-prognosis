"""Clinical variables alone and pathology-report fields alone, for cancer-specific
survival (Note S18; post hoc).

The Clin+Path model's 25 variables are split as HANCOCK groups them (8 clinical
variables, 17 pathology-report fields; Note S7, Table S3). A Cox model is fitted
on each part with clinpath_vs_staging.py's own functions (variance filter,
standardization on the training patients, penalty 1; seeds 42, 7 and 123; the
152 test patients), and compared with the same event-stratified paired
bootstrap:

  clin_path_vs_clinical  : the Clin+Path model minus the clinical-only model
                           (what the pathology-report fields add)
  clin_path_vs_pathology : the Clin+Path model minus the pathology-only model
                           (what the clinical variables add)
  pathology_vs_staging   : the pathology-only model minus the staging-only model
                           (what the other 15 report fields add to T and N)

Checks before anything new runs; if one fails, the module stops and writes
nothing:
  1. the refitted Clin+Path, staging-only and staging-plus-age-and-sex models
     give clinpath_vs_staging.json's concordance indexes (1e-9) and the same
     test risk scores as paired_bootstrap.staging_fits();
  2. paired_bootstrap.staging_records(10000) gives the intervals stored in
     paired_bootstrap.json (1e-12).

The new comparisons use one generator, default_rng(20261208), advanced through
the seeds 42, 7 and 123 and, within a seed, through the three comparisons in
the order above. Each pass (500, then 10,000 resamples) starts it afresh, as
paired_bootstrap.staging_records does. In each record, c_full is the
concordance index of the more extensive model and c_thin that of the smaller
one.

Run after model_inputs.py and paired_bootstrap.py.
Output: results/clinical_vs_pathology/clinical_vs_pathology.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np

warnings.filterwarnings("ignore")

from hancock_prognosis import paired_bootstrap as BR  # noqa: E402
from hancock_prognosis.paths import RESULTS_DIR  # noqa: E402

TB = BR.TB                                      # clinpath_vs_staging.py
OUT = RESULTS_DIR / "clinical_vs_pathology"
FIELDS_JSON = RESULTS_DIR / "model_inputs" / "model_inputs.json"
TB_JSON = BR.TB_JSON
BR_JSON = RESULTS_DIR / "paired_bootstrap" / "paired_bootstrap.json"
NEW_RNG = 20261208
B_PRINT = 10_000
KINDS = ("full", "staging", "staging_demo", "clinical", "pathology")
COMPARISONS = (                                 # (name, more extensive model, smaller model)
    ("clin_path_vs_clinical", "full", "clinical"),
    ("clin_path_vs_pathology", "full", "pathology"),
    ("pathology_vs_staging", "pathology", "staging"),
)
MODEL_NAMES = {"full": "Clin+Path model", "staging": "staging-only model",
               "staging_demo": "staging plus age and sex", "clinical": "clinical variables alone",
               "pathology": "pathology-report fields alone"}


# ------------------------------------------------------------------ the split of the 25 variables

def source_fields() -> dict[str, str]:
    """Source field -> "clinical" or "pathological", from model_inputs.json (Table S3)."""
    d = json.loads(FIELDS_JSON.read_text())
    groups = {f["raw_field"]: f["modality"] for f in d["fields"]}
    n_clin = sum(v == "clinical" for v in groups.values())
    n_path = sum(v == "pathological" for v in groups.values())
    if (len(groups), n_clin, n_path) != (25, 8, 17) or set(groups.values()) != {"clinical", "pathological"}:
        raise ValueError(f"model_inputs.json: {len(groups)} fields, {n_clin} clinical, {n_path} pathological")
    return groups


def column_field(col: str, fields) -> str:
    """The source field of an encoded column: the longest field name that the column equals or starts with
    followed by an underscore (resection_status_carcinoma_in_situ_* is not resection_status_*)."""
    hits = [f for f in fields if col == f or col.startswith(f + "_")]
    if not hits:
        raise ValueError(f"encoded column {col!r} matches no source field")
    return max(hits, key=len)


def split_columns(all_cols: list[str], groups: dict[str, str]) -> dict[str, list[str]]:
    clinical = [c for c in all_cols if groups[column_field(c, groups)] == "clinical"]
    pathology = [c for c in all_cols if groups[column_field(c, groups)] == "pathological"]
    if sorted(clinical + pathology) != sorted(all_cols) or set(clinical) & set(pathology):
        raise ValueError("the clinical and pathological columns do not partition the Clin+Path features")
    return {"clinical": clinical, "pathology": pathology}


def check_split_against_table_s3(groups: dict[str, str]) -> None:
    """Seed 42's 101 columns, mapped by column_field, must give model_inputs.json's own field of every column."""
    d = json.loads(FIELDS_JSON.read_text())
    for f in d["fields"]:
        for col in f["encoded_cols"]:
            if column_field(col, groups) != f["raw_field"]:
                raise ValueError(f"{col!r} maps to {column_field(col, groups)!r}, Table S3 says {f['raw_field']!r}")


# ------------------------------------------------------------------ fits

def fits(groups: dict[str, str]) -> list[dict]:
    """clinpath_vs_staging.main's fitting loop with two more feature sets: per seed, the test durations and
    events, and the test risk scores and concordance indexes of the five models."""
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
        y_tr, y_te = store.targets.loc[tr], store.targets.loc[te]
        d = np.asarray(y_te["duration"].values)
        e = np.asarray(y_te["event"].astype(int).values)
        cols = {k: TB._select_columns(all_cols, k) for k in ("full", "staging", "staging_demo")}
        cols.update(split_columns(all_cols, groups))
        if not set(cols["staging"]) <= set(cols["pathology"]):
            raise ValueError(f"seed {seed}: the staging columns are not all pathology-report columns")
        risks, cs, ndims = {}, {}, {}
        for k in KINDS:
            r, nd = TB._fit_predict(df_tr, df_te, y_tr, cols[k])
            risks[k] = np.asarray(r)
            cs[k] = float(TB.concordance_index(d, -risks[k], e))
            ndims[k] = nd
        out.append({"seed": seed, "n_train": len(tr), "n_test": len(te), "n_events": int(e.sum()),
                    "n_encoded_full": len(all_cols), "d": d, "e": e, "risks": risks, "c": cs,
                    "n_dims_fit": ndims, "n_columns": {k: len(v) for k, v in cols.items()},
                    "columns": {k: cols[k] for k in ("clinical", "pathology", "staging")}})
    return out


# ------------------------------------------------------------------ checks

def check_refits(F: list[dict]) -> dict:
    """Check 1: the three printed models' concordance indexes and risk scores."""
    tb = json.loads(TB_JSON.read_text())
    stored = {r["seed"]: r["c"] for r in tb["per_seed"]}
    ref = {f["seed"]: f for f in BR.staging_fits()}
    rows = []
    for f in F:
        for k in ("full", "staging", "staging_demo"):
            diff = abs(f["c"][k] - stored[f["seed"]][k])
            same_risks = bool(np.array_equal(f["risks"][k], ref[f["seed"]]["risks"][k]))
            rows.append({"seed": f["seed"], "model": k, "c": f["c"][k], "c_stored": stored[f["seed"]][k],
                         "abs_diff": diff, "same_risks_as_paired_bootstrap": same_risks})
    ok = all(r["abs_diff"] <= 1e-9 and r["same_risks_as_paired_bootstrap"] for r in rows)
    return {"ok": ok, "rows": rows}


def check_printed_intervals() -> dict:
    """Check 2: paired_bootstrap.staging_records(10000) against paired_bootstrap.json's staging records."""
    stored = json.loads(BR_JSON.read_text())["staging"]
    got = BR.staging_records(B_PRINT)
    rows = []
    for kind in BR.KINDS:
        for a, b in zip(got[kind]["per_seed"], stored[kind]["per_seed"], strict=True):
            for fld in ("delta_c", "lo_500", "hi_500", "lo", "hi"):
                rows.append({"kind": kind, "seed": a["seed"], "field": fld, "got": a[fld], "stored": b[fld],
                             "abs_diff": abs(a[fld] - b[fld])})
    ok = all(r["abs_diff"] <= 1e-12 for r in rows)
    return {"ok": ok, "max_abs_diff": max(r["abs_diff"] for r in rows), "n_values": len(rows), "rows": rows}


# ------------------------------------------------------------------ the new comparisons

def new_records(F: list[dict], B: int) -> dict:
    rows: dict = {}
    for b in BR._passes(B):
        rng = np.random.default_rng(NEW_RNG)
        rows[b] = {name: [] for name, _a, _z in COMPARISONS}
        for f in F:
            for name, a, z in COMPARISONS:
                deltas = BR._tb_paired_bootstrap(f["d"], f["e"], f["risks"][a], f["risks"][z], rng, b)
                lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
                rows[b][name].append(BR._row(f["seed"], f["n_test"], f["n_events"], deltas, lo, hi,
                                             c_full=f["c"][a], c_thin=f["c"][z], delta_c=f["c"][a] - f["c"][z]))
    recs = {}
    for name, a, z in COMPARISONS:
        rec = BR._record(rows[BR.B_STORED][name], rows[B][name])
        recs[name] = {"more_extensive": a, "smaller": z, "more_extensive_name": MODEL_NAMES[a],
                      "smaller_name": MODEL_NAMES[z], **rec}
    return recs


def main() -> int:
    t0 = time.time()
    groups = source_fields()
    check_split_against_table_s3(groups)
    print("split: 8 clinical, 17 pathological source fields; Table S3's mapping reproduced")
    F = fits(groups)
    for f in F:
        print(f"  seed {f['seed']:>3}: n_test {f['n_test']}, events {f['n_events']}, columns "
              + ", ".join(f"{k} {f['n_columns'][k]}" for k in KINDS) + " | c "
              + ", ".join(f"{k} {f['c'][k]:.4f}" for k in KINDS))
    c1 = check_refits(F)
    print(f"check 1 (refits): {'OK' if c1['ok'] else 'FAILED'}")
    if not c1["ok"]:
        print(json.dumps(c1, indent=1))
        return 1
    c2 = check_printed_intervals()
    print(f"check 2 (printed staging-only intervals at {B_PRINT:,}): {'OK' if c2['ok'] else 'FAILED'}, "
          f"max abs diff {c2['max_abs_diff']:.2e} over {c2['n_values']} values")
    if not c2["ok"]:
        print(json.dumps(c2, indent=1))
        return 1
    comps = new_records(F, B_PRINT)
    for name, rec in comps.items():
        print(f"  {name}: mean Δc {rec['mean_delta_c']:+.4f}, CIs {rec['ci_envelope_lo']:+.4f} to "
              f"{rec['ci_envelope_hi']:+.4f}, {rec['n_seeds_lo_above_zero']} of 3 above zero "
              f"(at 500: {rec['n_seeds_lo_above_zero_500']} of 3)")
    res = {
        "post_hoc": True,
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versions": BR.versions(),
        "protocol": "clinpath_vs_staging's fitting functions (variance filter, StandardScaler on the training "
                    "patients, lifelines CoxPHFitter penalizer 1.0); seeds 42/7/123; cancer-specific survival; the "
                    "152 test patients; paired_bootstrap's event-stratified paired bootstrap at 500 and 10,000 "
                    f"resamples, generator default_rng({NEW_RNG}) advanced through the seeds and, within a seed, "
                    "through the comparisons in order, started afresh for each pass.",
        "split": "HANCOCK's own: the 8 clinical and 17 pathological source fields of model_inputs.json "
                 "(Table S3); each encoded column goes with its source field.",
        "models": MODEL_NAMES,
        "per_seed": [{k: v for k, v in f.items() if k not in ("d", "e", "risks")} for f in F],
        "mean_c": {k: mean(f["c"][k] for f in F) for k in KINDS},
        "check_refits": c1,
        "check_printed_intervals": c2,
        "comparisons": comps,
        "runtime_s": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clinical_vs_pathology.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {OUT / 'clinical_vs_pathology.json'} in {res['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
