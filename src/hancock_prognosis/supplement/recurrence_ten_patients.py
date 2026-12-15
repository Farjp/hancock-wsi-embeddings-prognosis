"""Recurrence with the 10 patients whose first event precedes first treatment
(Note S17).

Time to recurrence counts from first treatment (data/preprocessing.py,
_build_disease_recurrence_targets), and the shared code drops the 10 of the 763
patients whose first recurrence, metastasis or progression is dated before
first treatment: 753 patients, 175 events. Under this module's rule a patient's
event is the earliest of days_to_recurrence, days_to_metastasis_1 and
days_to_progress_1 on or after days_to_first_treatment; a patient with none is
censored at days_to_last_information. The rule holds inside this process only
(rule_on); every other module keeps 753.

Repeated with 763 patients: the Clin+Path model's concordance index for
recurrence, through the functions of clinpath_recurrence.py, and the two
recurrence WSI comparisons (primary-tumor and lymph-node WSI) under the first
and the main analysis, through the functions of complementarity.py as
wsi_comparisons.py calls them.

No new value counts unless every check passes:
  - with the rule, the 753 patients keep their durations and events, and
    exactly the patients whose first event precedes first treatment are added
    (10 patients, 4 events);
  - without the rule, the same code reproduces every stored value of
    clinpath_recurrence.py and of the recurrence rows of wsi_comparisons.py,
    per seed and over the seeds;
  - every record, with and without the rule, has seeds 42, 7 and 123 and the
    expected test patients and events.

The output also counts the 10 added patients recorded as metastatic at
diagnosis (primarily_metastasis = "yes" in the clinical data): Note S17's
"Six of the 10".

Run after clinpath_recurrence.py and wsi_comparisons.py.
Output: results/recurrence_ten_patients/recurrence_ten_patients.json
"""
from __future__ import annotations

import json
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from hancock_prognosis import clinpath_recurrence as REC_CLINPATH  # noqa: E402
from hancock_prognosis import wsi_comparisons as NS  # noqa: E402
from hancock_prognosis.data import preprocessing as PP  # noqa: E402
from hancock_prognosis.data.splits import get_splits  # noqa: E402
from hancock_prognosis.paths import RESULTS_DIR, SEEDS, load_config, results_dir  # noqa: E402

SI = NS.SI
OUT = results_dir("recurrence_ten_patients")
N_BOOTSTRAP = 500
EVENT_COLS = ("days_to_recurrence", "days_to_metastasis_1", "days_to_progress_1")
DAYS_PER_MONTH = 30.4375
TOL = 1e-6
CELLS = (("rec_pt", "primary_tumor"), ("rec_ln", "lymphnode"))
# The spec's counts ("Expected counts with the rule", "Reproduction targets"):
# "all" is (patients, events); the others are (test patients, events) in every
# seed; "added" is (patients, events) of those the rule adds.
EXPECTED = {
    "rule_off": {"all": (753, 175), "clinpath": (148, 35), "rec_pt": (142, 33), "rec_ln": (71, 17)},
    "rule_on": {"all": (763, 179), "clinpath": (152, 37), "rec_pt": (146, 35), "rec_ln": (73, 18)},
    "added": (10, 4),
}


# ------------------------------------------------------------------ the rule

def _days(clinical_df: pd.DataFrame, name: str) -> pd.Series:
    if name in clinical_df.columns:
        return pd.to_numeric(clinical_df[name], errors="coerce")
    return pd.Series(np.nan, index=clinical_df.index)


def rule_targets(clinical_df: pd.DataFrame) -> pd.DataFrame:
    """Time to recurrence under the rule, in place of
    _build_disease_recurrence_targets (same input, same output columns).

    The event is the earliest of EVENT_COLS on or after days_to_first_treatment;
    a patient with none is censored at days_to_last_information. Duration in
    months from first treatment. As in the shared function, patients without a
    first-treatment day or with a negative duration are dropped.
    """
    required = {"days_to_first_treatment", "days_to_last_information"}
    missing = required - set(clinical_df.columns)
    if missing:
        raise ValueError(f"time-to-recurrence targets require columns: {missing}")
    days_to_tx = _days(clinical_df, "days_to_first_treatment")
    events = pd.concat([_days(clinical_df, c) for c in EVENT_COLS], axis=1)
    first = events.where(events.ge(days_to_tx, axis=0)).min(axis=1, skipna=True)

    targets = pd.DataFrame(index=clinical_df.index)
    targets["event"] = first.notna().astype(int)
    duration_days = first.fillna(_days(clinical_df, "days_to_last_information")) - days_to_tx
    targets["duration"] = duration_days / DAYS_PER_MONTH
    targets = targets.loc[days_to_tx.notna()]
    return targets.loc[~(targets["duration"] < 0)]


def pre_treatment_ids(clinical_df: pd.DataFrame) -> set[str]:
    """Patients with a first-treatment day whose earliest recurrence, metastasis
    or progression is dated before it."""
    days_to_tx = _days(clinical_df, "days_to_first_treatment")
    first = pd.concat([_days(clinical_df, c) for c in EVENT_COLS], axis=1).min(axis=1, skipna=True)
    return {str(p) for p in clinical_df.index[(first < days_to_tx).to_numpy()]}


@contextmanager
def rule_on():
    """Within the block every time-to-recurrence target built in this process
    follows the rule: extract_survival_targets looks up
    _build_disease_recurrence_targets when it is called. The shared function is
    restored on exit, also after an error."""
    original = PP._build_disease_recurrence_targets
    PP._build_disease_recurrence_targets = rule_targets
    try:
        yield
    finally:
        PP._build_disease_recurrence_targets = original


# ------------------------------------------------------------------ checks

CLINPATH_FILE = RESULTS_DIR / "clinpath_recurrence" / "clinpath_recurrence.json"
NS_FILE = RESULTS_DIR / "wsi_comparisons" / "wsi_comparisons.json"
# The stored records behind the recurrence rows of Tables 1, S4 and S5:
# (cell, part, file, key path) in wsi_comparisons.json.
REPRO = [(cell, part, NS_FILE, ("cells", cell) + (("test_b",) if part == "test_b" else ("test_c", part)))
         for cell, _m in CELLS for part in ("test_b", "main", "nested")]
PARTS = (("test_b", "standalone"), ("main", "main design"), ("nested", "nested design"))
CELL_NAME = {"rec_pt": "primary-tumor WSI", "rec_ln": "lymph-node WSI"}
# Stored fields that are not results: labels, the c-index file's fixed
# settings, and the first analysis's verdict labels.
NOT_COMPARED = {"per_seed", "modality", "cohort", "endpoint", "penalizer", "B", "stratified_by",
                "verdict"}


def _row(check: str, what: str, field: str, expected, got, seed=None) -> dict:
    return {"check": check, "what": what, "seed": seed, "field": field,
            "expected": expected, "got": got, "ok": bool(got == expected)}


def _pe(targets: pd.DataFrame) -> str:
    return f"{len(targets)} / {int(targets['event'].sum())}"


def target_rows(off: pd.DataFrame, on: pd.DataFrame, clinical_df: pd.DataFrame,
                expected: dict = EXPECTED) -> list[dict]:
    """The outcome data without the rule (off) against those with it (on).

    Every patient of off is in on with the same duration and event (exactly);
    the patients on adds are exactly those whose first event precedes first
    treatment; the totals and the added patients and events equal expected.
    """
    common = off.index.intersection(on.index)
    a, b = off.loc[common], on.loc[common]
    same_duration = (a["duration"] == b["duration"]) | (a["duration"].isna() & b["duration"].isna())
    added = on.loc[on.index.difference(off.index)]
    return [
        _row("targets", "all patients, rule off", "patients / events",
             "%d / %d" % expected["rule_off"]["all"], _pe(off)),
        _row("targets", "all patients, rule on", "patients / events",
             "%d / %d" % expected["rule_on"]["all"], _pe(on)),
        _row("targets", "kept patients", "lost", 0, len(off.index.difference(on.index))),
        _row("targets", "kept patients", "durations that differ", 0, int((~same_duration).sum())),
        _row("targets", "kept patients", "events that differ", 0,
             int((a["event"] != b["event"]).sum())),
        _row("targets", "added patients", "same as those with an event before first treatment",
             True, {str(p) for p in added.index} == pre_treatment_ids(clinical_df)),
        _row("targets", "added patients", "patients / events", "%d / %d" % expected["added"],
             _pe(added)),
    ]


def _same(want, got, tol: float) -> bool:
    """A float within tol, a list element by element, anything else exactly."""
    if isinstance(want, float):
        return isinstance(got, (int, float)) and abs(got - want) <= tol
    if isinstance(want, list):
        return (isinstance(got, list) and len(got) == len(want)
                and all(_same(w, g, tol) for w, g in zip(want, got)))
    return got == want


def compare_records(stored: list[dict], new: list[dict], tol: float = TOL) -> list[dict]:
    """One row per seed and stored field (the seed aside): a float must agree
    within tol, anything else exactly. A seed in only one of the two lists, or a
    stored field the new record lacks, fails."""
    new_by = {r["seed"]: r for r in new}
    stored_seeds = {r["seed"] for r in stored}
    rows = []
    for ref in stored:
        got = new_by.get(ref["seed"])
        if got is None:
            rows.append({"seed": ref["seed"], "field": "record", "expected": "present",
                         "got": None, "ok": False})
            continue
        for f, want in ref.items():
            if f == "seed":
                continue
            rows.append({"seed": ref["seed"], "field": f, "expected": want, "got": got.get(f),
                         "ok": f in got and _same(want, got[f], tol)})
    for got in new:
        if got["seed"] not in stored_seeds:
            rows.append({"seed": got["seed"], "field": "record", "expected": None,
                         "got": "present", "ok": False})
    return rows


def compare_summary_fields(stored: dict, new: dict, tol: float = TOL) -> list[dict]:
    """One row per stored field outside the per-seed records (NOT_COMPARED
    aside), for all seeds: compared as in compare_records; a field the new
    record lacks fails."""
    return [{"seed": "all", "field": f, "expected": want, "got": new.get(f),
             "ok": f in new and _same(want, new[f], tol)}
            for f, want in stored.items() if f not in NOT_COMPARED]


def _part(cell: dict, part: str) -> dict:
    return cell["test_b"] if part == "test_b" else cell["test_c"][part]


def _records(run: dict) -> list[tuple[str, str, list[dict]]]:
    """(key, name, per-seed records) of a run: the c-index, then each cell's parts."""
    out = [("clinpath", "Clin+Path model c-index", run["clinpath"]["per_seed"])]
    for key, _m in CELLS:
        for part, name in PARTS:
            out.append((key, f"{CELL_NAME[key]}, {name}", _part(run["cells"][key], part)["per_seed"]))
    return out


def reproduction_rows(run: dict, stored: list[dict], tol: float = TOL) -> list[dict]:
    """The run without the rule against every stored record (load_stored): the
    per-seed records, then the fields over all seeds."""
    rows = []
    for s in stored:
        if s["cell"] == "clinpath":
            name, new = "Clin+Path model c-index", run["clinpath"]
        else:
            name = f"{CELL_NAME[s['cell']]}, {dict(PARTS)[s['part']]}"
            new = _part(run["cells"][s["cell"]], s["part"])
        found = (compare_records(s["record"]["per_seed"], new["per_seed"], tol)
                 + compare_summary_fields(s["record"], new, tol))
        rows += [{"check": "reproduction", "what": name, "source": s["source"], **r} for r in found]
    return rows


def count_rows(run: dict, expected: dict, label: str) -> list[dict]:
    """Every record of a run: seeds 42, 7 and 123 in that order, and in each seed
    the expected test patients and events (expected[key] = (patients, events))."""
    rows = []
    for key, name, per_seed in _records(run):
        what = f"{label}: {name}"
        for r in per_seed:
            rows.append(_row("counts", what, "test patients / events", "%d / %d" % expected[key],
                             f"{r['n_test']} / {r['n_events']}", seed=r["seed"]))
        rows.append(_row("counts", what, "seeds", list(SEEDS), [r["seed"] for r in per_seed]))
    return rows


def load_stored() -> list[dict]:
    """Every stored record the run without the rule must give back, as
    {"cell", "part", "source", "record"}: the c-index record (cell "clinpath",
    part None), then REPRO's records."""
    out = [{"cell": "clinpath", "part": None, "source": file_record(CLINPATH_FILE)["path"],
            "record": json.loads(CLINPATH_FILE.read_text())}]
    for cell, part, path, keys in REPRO:
        rec = json.loads(path.read_text())
        for k in keys:
            rec = rec[k]
        out.append({"cell": cell, "part": part,
                    "source": f"{file_record(path)['path']}: {' / '.join(keys)}", "record": rec})
    return out


def file_record(path: Path) -> dict:
    """The file's path from the results folder."""
    return {"path": str(Path(path).relative_to(RESULTS_DIR))}


# ------------------------------------------------------------------ run

RULE = ("event: the earliest of days_to_recurrence, days_to_metastasis_1 and days_to_progress_1 on "
        "or after days_to_first_treatment; none: censored at days_to_last_information; duration "
        "from days_to_first_treatment in months of 30.4375 days")


def clinpath_model() -> dict:
    """The Clin+Path model's concordance index for recurrence, as clinpath_recurrence.main
    computes it (that function writes the stored file, so it is not called): one
    generator, advanced across the seeds in order."""
    rng = np.random.default_rng(REC_CLINPATH.BOOTSTRAP_RNG_SEED)
    per_seed = []
    for seed in SEEDS:
        d, e, r = REC_CLINPATH._fit_cox_get_test_scores(seed)
        point, lo, hi, w, samples = REC_CLINPATH._bootstrap_ci(d, e, r, rng=rng)
        per_seed.append({
            "seed": seed, "n_test": int(len(d)), "n_events": int(e.sum()),
            "c_index": point, "ci_lower": lo, "ci_upper": hi, "ci_width": w,
            "ci_half_width": w / 2,
            "bootstrap_mean": float(samples.mean()),
            "bootstrap_std": float(samples.std(ddof=1)),
        })
        print(f"  Clin+Path seed={seed:>3}  n_test={len(d)}  events={int(e.sum())}  "
              f"c={point:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    c_vals = [r["c_index"] for r in per_seed]
    return {"per_seed": per_seed, "mean_c_index": mean(c_vals),
            "c_index_range": [min(c_vals), max(c_vals)],
            "mean_ci_half_width": mean(r["ci_half_width"] for r in per_seed)}


def run_cell(key: str, modality: str) -> dict:
    """Test B, then Test C under the main and the nested design, as
    wsi_comparisons.run_cell calls them for recurrence."""
    label = f"{key}: all patients with the slide, full split"
    b = SI.test_b_modality_standalone(key, NS.standalone_getter(modality, "rfs_disease"), label)
    test_c = {design: SI.test_c_marginal(key, NS.designs_getter(modality, "rfs_disease"), label, **kw)
              for design, kw in NS.DESIGNS.items()}
    return {"modality": modality, "test_b": b, "test_c": test_c}


def run_all() -> dict:
    return {"clinpath": clinpath_model(), "cells": {key: run_cell(key, m) for key, m in CELLS}}


def _counts(targets: pd.DataFrame) -> dict:
    return {"n": int(len(targets)), "n_events": int(targets["event"].sum())}


def main() -> int:
    cfg = load_config("recurrence")
    clin = PP.load_clinical(Path(cfg.paths.clinical_json))
    off_t, _ = PP.extract_survival_targets(clin, n_time_bins=cfg.model.n_time_bins,
                                           target_kind="rfs_disease")
    with rule_on():
        on_t, _ = PP.extract_survival_targets(clin, n_time_bins=cfg.model.n_time_bins,
                                              target_kind="rfs_disease")
    rows = target_rows(off_t, on_t, clin)

    print("\n" + "#" * 78 + "\n# without the rule: the stored values must come back\n" + "#" * 78)
    off = run_all()
    print("\n" + "#" * 78 + "\n# with the rule\n" + "#" * 78)
    with rule_on():
        on = run_all()
    rows += reproduction_rows(off, load_stored())
    rows += count_rows(off, EXPECTED["rule_off"], "rule off")
    rows += count_rows(on, EXPECTED["rule_on"], "rule on")

    test_ids = set(get_splits(cfg.paths.split_file, val_fraction=cfg.model.val_fraction,
                              val_seed=SEEDS[0])[2])
    added = on_t.loc[on_t.index.difference(off_t.index)]
    added_test = added.loc[[p for p in added.index if p in test_ids]]
    payload = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "rule": RULE, "seeds": list(SEEDS), "tol": TOL, "b_boot": N_BOOTSTRAP,
        "cox_penalizer": REC_CLINPATH.COX_PENALIZER_PLAIN, "designs": NS.DESIGNS,
        "targets": {"rule_off": _counts(off_t), "rule_on": _counts(on_t),
                    "added": {**_counts(added), "n_test": int(len(added_test)),
                              "n_test_events": int(added_test["event"].sum()),
                              "n_primarily_metastasis": int(
                                  (clin.loc[added.index, "primarily_metastasis"] == "yes").sum())}},
        "runs": {"rule_off": off, "rule_on": on},
        "checks": rows, "checks_ok": all(r["ok"] for r in rows),
    }
    (OUT / "recurrence_ten_patients.json").write_text(json.dumps(payload, indent=2, default=str))
    for r in rows:
        if not r["ok"]:
            print("  FAILED:", r)
    n_ok = sum(r["ok"] for r in rows)
    print(f"\nwrote {OUT / 'recurrence_ten_patients.json'}")
    print(f"checks: {n_ok}/{len(rows)} pass")
    return 0 if payload["checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
