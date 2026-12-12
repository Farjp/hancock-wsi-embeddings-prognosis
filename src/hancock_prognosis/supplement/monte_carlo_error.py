"""Bounds that keep their 500 resamples and lie near their threshold (Note S8).

The paired intervals of Table 1 and of the staging comparison are recomputed
with 10,000 resamples (paired_bootstrap.py). Two kinds of interval keep their
500 resamples: intervals of a single model's concordance index, and paired
intervals whose per-patient risk scores were not stored (blood biomarkers,
the 323 patients with both slide types, the 10 patients of Note S17, the
lymph-node ratio and the WSI+tissue-microarray comparison). For each of their
bounds, this module computes its distance from its threshold (0 for Delta c,
0.50 for a single model's concordance index) in Monte Carlo errors at
B = 500, (bound - threshold) / (0.1195 x (upper - lower) / 3.92), taking the
bootstrap standard deviation as the interval's width over 3.92. A bound within
two errors could fall on the other side of its threshold with more resamples.

Run after design_comparison.py, recurrence_ten_patients.py,
lymph_node_ratio.py and wsi_comparisons.py; the WSI+tissue-microarray
intervals are the stored deep-model outputs (results/deep_models/).
Output: results/monte_carlo_error/monte_carlo_error.json
"""
from __future__ import annotations

import json

from hancock_prognosis.paths import RESULTS_DIR, results_dir

SEEDS = (42, 7, 123)
DESIGNS = ("main", "nested")
# Monte Carlo standard error of a 2.5th (97.5th) percentile at B = 500, in
# bootstrap standard deviations: sqrt(0.025 x 0.975 / 500) / phi(1.96).
MC_SE_500 = 0.1195
DS_FILE = RESULTS_DIR / "design_comparison" / "design_comparison.json"
TEN_FILE = RESULTS_DIR / "recurrence_ten_patients" / "recurrence_ten_patients.json"
TMA_FILE = RESULTS_DIR / "deep_models" / "wsi_tma_bootstrap" / "bootstrap_summary.json"
LNR_FILE = RESULTS_DIR / "lymph_node_ratio" / "lymph_node_ratio.json"
NS_JSON = RESULTS_DIR / "wsi_comparisons" / "wsi_comparisons.json"
PAPER_DESIGN = {"main": "first analysis", "nested": "main analysis"}
TMA_ARCH = {"wsi_tma": "intermediate fusion", "wsi_tma_joint": "deep two-layer joint encoder",
            "wsi_tma_early": "early raw concatenation", "wsi_tma_late": "late score averaging"}


def stored_bounds() -> list[dict]:
    """Every bound that keeps its 500 resamples and that the paper prints or
    compares with a threshold: one entry per seed and bound, with its interval
    and its threshold (0 for Δc, 0.50 for a single model's concordance index)."""
    out: list[dict] = []

    def add(ref: str, what: str, source: str, rows: list[dict], c_index: bool = False) -> None:
        for r in rows:
            for bound in (("lo",) if c_index else ("lo", "hi")):
                out.append({"ref": ref, "what": what, "source": source, "seed": r["seed"],
                            "n_test": r.get("n_test"), "n_events": r.get("n_events"), "point": r["point"],
                            "bound": bound, "value": r["lower"] if bound == "lo" else r["upper"],
                            "lower": r["lower"], "upper": r["upper"], "threshold": 0.5 if c_index else 0.0})

    def delta_rows(per_seed: list[dict]) -> list[dict]:
        rows = [{"seed": s["seed"], "n_test": s["n_test"], "n_events": s["n_events"], "point": s["delta_c"],
                 "lower": s["delta_ci_lo"], "upper": s["delta_ci_hi"]} for s in per_seed]
        if [r["seed"] for r in rows] != list(SEEDS):
            raise ValueError("stored seeds are not 42, 7, 123")
        return rows

    ds = json.loads(DS_FILE.read_text())
    ds_rel = str(DS_FILE.relative_to(RESULTS_DIR))
    for name, label, what in (("blood", "CSS / Blood", "Blood biomarkers, cancer-specific survival, all 763 patients"),
                              ("ln323", "CSS / LN WSI", "Lymph-node WSI, cancer-specific survival, 323 patients"
                                                         " with both slide types"),
                              ("pt323", "CSS / PT WSI", "Primary-tumor WSI, cancer-specific survival, 323 patients"
                                                         " with both slide types")):
        for design, variant in (("main", "as_published"), ("nested", "nested")):
            add(f"{name}/{design}", f"{what}, {PAPER_DESIGN[design]}", f"{ds_rel}: full/{label}/{variant}",
                delta_rows(ds["full"][label][variant]["per_seed"]))
    ten = json.loads(TEN_FILE.read_text())
    ten_rel = str(TEN_FILE.relative_to(RESULTS_DIR))
    for name, cell, what in (("ten_pt", "rec_pt", "Primary-tumor WSI, recurrence, with the 10 patients"),
                             ("ten_ln", "rec_ln", "Lymph-node WSI, recurrence, with the 10 patients")):
        for design in DESIGNS:
            add(f"{name}/{design}", f"{what}, {PAPER_DESIGN[design]}",
                f"{ten_rel}: runs/rule_on/cells/{cell}/test_c/{design}",
                delta_rows(ten["runs"]["rule_on"]["cells"][cell]["test_c"][design]["per_seed"]))
    tma = json.loads(TMA_FILE.read_text())
    tma_rel = str(TMA_FILE.relative_to(RESULTS_DIR))
    for topo, arch in TMA_ARCH.items():
        per_seed = sorted((s for s in tma["per_seed"] if s["topology"] == topo), key=lambda s: SEEDS.index(s["seed"]))
        rows = [{"seed": s["seed"], "n_test": s["n_test"], "n_events": s["n_events"], "point": s["point_delta"],
                 "lower": s["ci_lower"], "upper": s["ci_upper"]} for s in per_seed]
        if [r["seed"] for r in rows] != list(SEEDS):
            raise ValueError(f"{topo}: seeds are not 42, 7, 123")
        add(f"tma/{topo}", f"Tissue microarrays added to WSI, {arch}, cancer-specific survival, 323 patients",
            f"{tma_rel}: per_seed[topology={topo}]", rows)
    nb = json.loads(LNR_FILE.read_text())["added_to_clin_path"]
    lo, hi = nb["ci_envelope"]
    add("lnr", "Lymph-node ratio added to the Clin+Path model, cancer-specific survival; only the range of"
        " the three seeds' intervals is stored, so z uses the range's width, which understates |z|",
        f"{LNR_FILE.relative_to(RESULTS_DIR)}: added_to_clin_path/ci_envelope",
        [{"seed": None, "point": nb["mean_delta_c"], "lower": lo, "upper": hi}])
    ns = json.loads(NS_JSON.read_text())
    ns_rel = str(NS_JSON.relative_to(RESULTS_DIR))
    for cell, what in (("css_pt", "Primary-tumor WSI alone, cancer-specific survival"),
                       ("css_ln", "Lymph-node WSI alone, cancer-specific survival"),
                       ("rec_ln", "Lymph-node WSI alone, recurrence")):
        rows = [{"seed": s["seed"], "n_test": s["n_test"], "n_events": s["n_events"], "point": s["c_index"],
                 "lower": s["ci_lower"], "upper": s["ci_upper"]} for s in ns["cells"][cell]["test_b"]["per_seed"]]
        add(f"alone/{cell}", f"{what}: the model's concordance index against 0.50",
            f"{ns_rel}: cells/{cell}/test_b", rows, c_index=True)
    return out


def triage(stored: list[dict]) -> list[dict]:
    """Each stored bound with its distance from its threshold in Monte Carlo
    errors at B = 500, (bound − threshold) ÷ (0.1195 × (upper − lower) ÷ 3.92),
    the bootstrap standard deviation being taken as the interval's width over
    3.92. A bound within two errors could fall on the other side of its
    threshold with more resamples."""
    rows = []
    for s in stored:
        sd = (s["upper"] - s["lower"]) / (2 * 1.96)
        z = (s["value"] - s["threshold"]) / (MC_SE_500 * sd)
        rows.append({**s, "z": z, "within_two_errors": abs(z) <= 2.0})
    return rows


def main() -> int:
    rows = triage(stored_bounds())
    near = [r for r in rows if r["within_two_errors"]]
    out = {"mc_se_500": MC_SE_500, "n_bounds": len(rows), "n_within_two_errors": len(near),
           "within_two_errors": near, "bounds": rows}
    path = results_dir("monte_carlo_error") / "monte_carlo_error.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    for r in near:
        print(f"  {r['ref']:<18} seed {r['seed']!s:>4} {r['bound']}: {r['value']:+.3f} "
              f"(threshold {r['threshold']}, z {r['z']:+.2f})  {r['what']}")
    print(f"{len(near)} of {len(rows)} bounds lie within two Monte Carlo errors of their threshold")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
