"""First analysis and main analysis, for blood biomarkers and for the 323
patients with both slide types (cancer-specific survival).

Each comparison is run under both designs (Note S12):

  as_published  our first analysis: the Clin+Path features enter the model
                with the added modality as 16 principal components, and the
                Clin+Path model keeps a fixed penalty of 1
  nested        the main analysis: the model with the added modality holds
                every Clin+Path feature unchanged plus the modality's 16
                principal components, and both models choose their penalty by
                the same cross-validation

Comparisons: lymph-node WSI and primary-tumor WSI in the 323 patients with both
slide types (Note S16), and blood biomarkers in all 763 patients (Notes S12 and
S13, Table S4). Patients, splits, seeds, the 16 principal components of the
modality and the event-stratified paired bootstrap (500 resamples) are the same
in both designs.

Output: results/design_comparison/design_comparison.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from hancock_prognosis import complementarity as SI  # noqa: E402
from hancock_prognosis.data.splits import get_splits  # noqa: E402
from hancock_prognosis.blood import aggregate_nearest_day0, load_blood_long  # noqa: E402
from hancock_prognosis.paths import load_config, results_dir  # noqa: E402

OUT = results_dir("design_comparison")

DESIGNS = {
    "as_published": dict(combined_clinical="pca", baseline_penalizer="fixed"),
    "nested": dict(combined_clinical="full", baseline_penalizer="cv"),
}


# ------------------------------------------------------------------ CSS cells

def _css_wsi_designs(modality):
    """Clinical + WSI on the 323 patients with both slide types (cancer-specific survival)."""
    return SI._wsi_design_getter_full_c(modality)


def _css_blood_designs():
    blood_long = load_blood_long(str(SI.BLOOD_PATH))
    blood_wide = aggregate_nearest_day0(blood_long)
    cfg = load_config("css")
    tr0, _v, te0 = get_splits(str(SI.FULL_SPLIT),
                              val_fraction=cfg.model.val_fraction, val_seed=42)
    cohort_ids = list(tr0) + list(te0)
    return SI._blood_design_getter_c(blood_wide, cohort_ids)


# ------------------------------------------------------------------ driver

def main():
    cells = [
        ("CSS / LN WSI", "matched pathology (n=323)", _css_wsi_designs("lymphnode")),
        ("CSS / PT WSI", "matched pathology (n=323)", _css_wsi_designs("primary_tumor")),
        ("CSS / Blood", "full in-distribution (n=763)", _css_blood_designs()),
    ]

    results = {}
    for name, cohort, getter in cells:
        results[name] = {}
        for design, kwargs in DESIGNS.items():
            print("\n" + "#" * 78)
            print(f"# {name}  [{design}]  {kwargs}")
            print("#" * 78)
            results[name][design] = SI.test_c_marginal(
                name, getter, cohort, **kwargs)

    # ---- comparison table -------------------------------------------------
    rows = []
    for name, by_design in results.items():
        a, n = by_design["as_published"], by_design["nested"]
        rows.append({
            "cell": name,
            "as_published": {
                "mean_delta_c": a["mean_delta_c"],
                "ci_envelope": [a["ci_envelope_lo"], a["ci_envelope_hi"]],
                "mean_martingale_r2": a["mean_martingale_r2"],
                "seeds_ci_excludes_zero": a["n_seeds_ci_excludes_zero"],
                "seeds_gate_pass": a["n_seeds_gate_pass"],
                "verdict": a["aggregate_verdict"]},
            "nested": {
                "mean_delta_c": n["mean_delta_c"],
                "ci_envelope": [n["ci_envelope_lo"], n["ci_envelope_hi"]],
                "mean_martingale_r2": n["mean_martingale_r2"],
                "seeds_ci_excludes_zero": n["n_seeds_ci_excludes_zero"],
                "seeds_gate_pass": n["n_seeds_gate_pass"],
                "verdict": n["aggregate_verdict"]},
            "shift_delta_c": n["mean_delta_c"] - a["mean_delta_c"],
            "verdict_changed": a["aggregate_verdict"] != n["aggregate_verdict"],
        })

    payload = {
        "question": "How does Δc change when the model with the added modality holds "
                    "every Clin+Path feature unchanged and both models choose their "
                    "penalty by the same cross-validation (main analysis), against our "
                    "first analysis?",
        "designs": DESIGNS,
        "unchanged": ["patients", "splits", "seeds 42/7/123", "16 principal components of the modality",
                      "B=500 event-stratified paired bootstrap", "R² of the martingale residuals"],
        "comparison": rows,
        "any_verdict_changed": any(r["verdict_changed"] for r in rows),
        "full": results,
    }
    (OUT / "design_comparison.json").write_text(
        json.dumps(payload, indent=2, default=str))

    print("\n" + "=" * 96)
    print(f"{'cell':<40} {'published Δc':>13} {'nested Δc':>11} {'shift':>8} "
          f"{'excl0':>7} {'verdict':>14}")
    print("=" * 96)
    for r in rows:
        print(f"{r['cell']:<40} {r['as_published']['mean_delta_c']:>+13.4f} "
              f"{r['nested']['mean_delta_c']:>+11.4f} {r['shift_delta_c']:>+8.4f} "
              f"{r['as_published']['seeds_ci_excludes_zero']}→"
              f"{r['nested']['seeds_ci_excludes_zero']:<5} "
              f"{r['nested']['verdict']:>14}"
              + ("  ** CHANGED **" if r["verdict_changed"] else ""))
    print("=" * 96)
    print(f"any verdict changed: {payload['any_verdict_changed']}")
    print(f"wrote {OUT / 'design_comparison.json'}")


if __name__ == "__main__":
    main()
