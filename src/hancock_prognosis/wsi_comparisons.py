"""WSI comparisons of the main text (Table 1) and by nodal stage (Note S16).

For each endpoint (cancer-specific survival and recurrence) and slide type
(primary-tumor and lymph-node WSI), the Clin+Path model and the model with the
added WSI are fitted on the training patients who have that slide and scored
on the test patients who have it, under two designs:

  nested  the main analysis: the model with the added WSI holds every
          Clin+Path feature unchanged plus the 16 principal components of the
          WSI embeddings; both models choose their penalty by the same 5-fold
          cross-validation
  main    our first analysis (Note S12): the Clin+Path features enter the
          model with the added WSI as 16 principal components, and the
          Clin+Path model keeps a fixed penalty of 1

Delta c is read on all test patients and, separately, on the node-negative
(N0) and node-positive (N+) test patients; the models are fitted on all
patients with the slide, and only the evaluation is split by pN. The 95% CIs
here use 500 paired bootstrap resamples; paired_bootstrap.py recomputes them
with 10,000 from the per-patient test scores written here.

Output: results/wsi_comparisons/wsi_comparisons.json, and the per-patient test
scores in scores_local.json (kept out of git, see .gitignore).
"""
from __future__ import annotations

import copy
import json
import warnings
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Callable

import numpy as np

warnings.filterwarnings("ignore")

from hancock_prognosis import complementarity as SI  # noqa: E402
from hancock_prognosis.data.preprocessing import build_feature_store, load_pathological  # noqa: E402
from hancock_prognosis.data.splits import get_splits  # noqa: E402
from hancock_prognosis.paths import DATA_DIR, load_config, results_dir  # noqa: E402

PATHOLOGICAL_JSON = DATA_DIR / "StructuredData" / "pathological_data.json"
OUT = results_dir("wsi_comparisons")

DESIGNS = {
    "main": {"combined_clinical": "pca", "baseline_penalizer": "fixed"},
    "nested": {"combined_clinical": "full", "baseline_penalizer": "cv"},
}
CELLS = [
    ("css_pt", "primary_tumor", "os"),
    ("css_ln", "lymphnode", "os"),
    ("rec_pt", "primary_tumor", "rfs_disease"),
    ("rec_ln", "lymphnode", "rfs_disease"),
]
# One generator per group, advanced across the seeds the way test_c_marginal
# advances its own; the main analysis's generator is never touched.
SUBGROUP_RNG = {"N0": SI.BOOT_RNG_SEED + 301, "N+": SI.BOOT_RNG_SEED + 302}

N_PLUS_CODES = ("pN1", "pN1a", "pN2", "pN2a", "pN2b", "pN2c", "pN3", "pN3b")
# Per-patient fields that test_c_marginal(keep_scores=True) adds to each seed's record
SCORE_KEYS = ("test_ids", "test_duration", "test_event", "risk_baseline_te", "risk_augmented_te")


# ------------------------------------------------------------------ nodal groups

def pn_group(code: str) -> str:
    """pN_stage code -> "N0", "N+" or "NX". Any other code raises."""
    if code == "pN0":
        return "N0"
    if code == "NX":
        return "NX"
    if code in N_PLUS_CODES:
        return "N+"
    raise ValueError(f"unknown pN_stage code {code!r}")


def pn_groups() -> dict[str, str]:
    """Patient id -> nodal group, from the pathology report's pN_stage."""
    path = load_pathological(PATHOLOGICAL_JSON)
    return {str(pid): pn_group(str(code)) for pid, code in path["pN_stage"].items()}


def group_counts(test_ids: list[str], test_event: list[int],
                 groups: dict[str, str]) -> dict[str, dict]:
    """Test patients and events in all, N0, N+ and NX."""
    missing = [p for p in test_ids if p not in groups]
    if missing:
        raise ValueError(f"{len(missing)} test ids have no nodal group, e.g. {missing[0]!r}")
    out = {"all": {"n": len(test_ids), "n_events": int(sum(test_event))}}
    for grp in ("N0", "N+", "NX"):
        ev = [e for p, e in zip(test_ids, test_event) if groups[p] == grp]
        out[grp] = {"n": len(ev), "n_events": int(sum(ev))}
    return out


# ------------------------------------------------------------------ cohorts

def _config(target_kind: str):
    cfg = load_config("recurrence")
    cfg.model.target_kind = target_kind
    return cfg


def _wsi_store(cfg, train_ids, modality: str):
    return build_feature_store(
        cfg.paths, train_ids=list(train_ids),
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk,
        target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=(modality == "lymphnode"),
        use_wsi_primary_tumor=(modality == "primary_tumor"),
        use_clinicopath=True, wsi_aggregation="mean", tma_only=False,
    )


def standalone_getter(modality: str, target_kind: str) -> Callable[[int], tuple]:
    """(X_tr, X_te, y_tr, y_te): modality features only, all patients with the
    slide in the full split."""
    def _get(seed):
        cfg = _config(target_kind)
        tr, _v, te = get_splits(cfg.paths.split_file,
                                val_fraction=cfg.model.val_fraction, val_seed=seed)
        store = _wsi_store(cfg, tr, modality)
        wdf = store.wsi_lymphnode if modality == "lymphnode" else store.wsi_primary_tumor
        ktr = [p for p in tr if p in wdf.index and p in store.targets.index]
        kte = [p for p in te if p in wdf.index and p in store.targets.index]
        return wdf.loc[ktr], wdf.loc[kte], store.targets.loc[ktr], store.targets.loc[kte]
    return _get


def designs_getter(modality: str, target_kind: str) -> Callable[[int], dict]:
    """Clinical and modality designs on the same patients: all with the slide
    in the full split."""
    def _get(seed):
        cfg = _config(target_kind)
        tr, _v, te = get_splits(cfg.paths.split_file,
                                val_fraction=cfg.model.val_fraction, val_seed=seed)
        store = _wsi_store(cfg, tr, modality)
        wdf = store.wsi_lymphnode if modality == "lymphnode" else store.wsi_primary_tumor
        cdf = store.clinicopathological_features

        def ids_in(ids):
            return [p for p in ids
                    if p in cdf.index and p in wdf.index and p in store.targets.index]
        a, b = ids_in(tr), ids_in(te)
        return {
            "clinical_X_tr": cdf.loc[a], "clinical_X_te": cdf.loc[b],
            "modality_X_tr": wdf.loc[a], "modality_X_te": wdf.loc[b],
            "y_tr": store.targets.loc[a], "y_te": store.targets.loc[b],
        }
    return _get


# ------------------------------------------------------------------ N0 and N+ subgroups

def same_test_ids(c_results: list[dict]) -> list[str]:
    """The test ids shared by every seed of every design; ValueError if any differ."""
    ref = None
    for c in c_results:
        for r in c["per_seed"]:
            ids = list(r["test_ids"])
            if ref is None:
                ref = ids
            elif ids != ref:
                raise ValueError(f"test ids differ at seed {r['seed']}")
    if ref is None:
        raise ValueError("no per-seed records")
    return ref


def subgroup_result(c_result: dict, groups: dict[str, str], group: str,
                     rng_seed: int) -> dict:
    """Paired Δc of the two fitted models on the test patients in one group.

    Same event-stratified paired bootstrap as the main analysis
    (SI._paired_bootstrap_delta, B = 500), on its own generator, advanced across
    the seeds in order. Needs records made with test_c_marginal(keep_scores=True).
    """
    rng = np.random.default_rng(rng_seed)
    per_seed, reason = [], None
    for r in c_result["per_seed"]:
        mask = np.array([groups.get(p) == group for p in r["test_ids"]], dtype=bool)
        d = np.asarray(r["test_duration"], dtype=float)[mask]
        e = np.asarray(r["test_event"], dtype=int)[mask]
        row = {"seed": r["seed"], "n_test": int(mask.sum()), "n_events": int(e.sum())}
        per_seed.append(row)
        if row["n_test"] == 0:
            reason = "no test patients"
            continue
        if row["n_events"] == 0:
            reason = "no test events"
            continue
        if row["n_events"] == row["n_test"]:
            reason = "no censored test patients"
            continue
        r_a = np.asarray(r["risk_baseline_te"], dtype=float)[mask]
        r_b = np.asarray(r["risk_augmented_te"], dtype=float)[mask]
        try:
            c_a, c_b, dc, lo, hi, deltas = SI._paired_bootstrap_delta(d, e, r_a, r_b, rng=rng)
        except ZeroDivisionError:  # lifelines: no admissible pair among these patients
            reason = "no comparable pair"
            continue
        row.update({"c_clinical": c_a, "c_combined": c_b, "delta_c": dc,
                    "delta_ci_lo": lo, "delta_ci_hi": hi, "n_boot": int(len(deltas))})
    estimable = bool(per_seed) and all("delta_c" in row for row in per_seed)
    out = {"group": group, "rng_seed": rng_seed, "estimable": estimable,
           "reason": None if estimable else reason, "per_seed": per_seed}
    if estimable:
        out["mean_delta_c"] = mean(row["delta_c"] for row in per_seed)
        out["ci_envelope_lo"] = min(row["delta_ci_lo"] for row in per_seed)
        out["ci_envelope_hi"] = max(row["delta_ci_hi"] for row in per_seed)
        out["n_seeds_ci_excludes_zero"] = sum(1 for row in per_seed if row["delta_ci_lo"] > 0.0)
    return out


# ------------------------------------------------------------------ run

def run_cell(key: str, modality: str, target_kind: str, groups: dict[str, str]) -> dict:
    """Test B, then Test C under both designs, then the N0 and N+ subgroups."""
    label = f"{key}: all patients with the slide, full split"
    b = SI.test_b_modality_standalone(key, standalone_getter(modality, target_kind), label)
    test_c, subgroups = {}, {}
    for design, kw in DESIGNS.items():
        c = SI.test_c_marginal(key, designs_getter(modality, target_kind), label,
                               keep_scores=True, **kw)
        test_c[design] = c
        subgroups[design] = {grp: subgroup_result(c, groups, grp, SUBGROUP_RNG[grp])
                             for grp in ("N0", "N+")}
    ids = same_test_ids(list(test_c.values()))
    return {"modality": modality, "target_kind": target_kind,
            "screen_applies": target_kind == "os",
            "test_b": b, "test_c": test_c, "subgroups": subgroups,
            "test_counts": group_counts(ids, test_c["main"]["per_seed"][0]["test_event"], groups)}


def split_scores(payload: dict) -> tuple[dict, dict]:
    """The payload without per-patient values, and those values on their own.

    The per-patient ids, follow-up, events and risk scores go to a separate
    local file, keyed by cell, design and seed, from which Δc can be re-read
    on any group (paired_bootstrap.py does so)."""
    public = copy.deepcopy(payload)
    scores = {}
    for key, cell in public["cells"].items():
        for design, c in cell["test_c"].items():
            scores.setdefault(key, {})[design] = [
                {"seed": r["seed"], **{k: r.pop(k) for k in SCORE_KEYS if k in r}}
                for r in c["per_seed"]]
    return public, scores


def main() -> int:
    groups = pn_groups()
    cells = {}
    for key, modality, target_kind in CELLS:
        print("\n" + "#" * 78 + f"\n# {key}  ({modality}, {target_kind})\n" + "#" * 78)
        cells[key] = run_cell(key, modality, target_kind, groups)
    payload = {"run_at": datetime.now().isoformat(timespec="seconds"),
               "designs": DESIGNS, "subgroup_rng": SUBGROUP_RNG, "cells": cells}
    public, scores = split_scores(payload)
    (OUT / "wsi_comparisons.json").write_text(json.dumps(public, indent=2, default=str))
    (OUT / "scores_local.json").write_text(json.dumps(scores, default=str))
    print(f"\nwrote {OUT / 'wsi_comparisons.json'} and scores_local.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
