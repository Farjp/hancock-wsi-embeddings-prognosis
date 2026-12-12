"""Paired bootstrap of the change in concordance index when tissue-microarray inputs are added to WSI.

For each of the four WSI+tissue-microarray architectures and each seed,
resamples the 69 test patients 500 times (event-stratified, the same patients
for both models) and takes the change in concordance index,
Delta c = c(WSI+TMA model) - c(WSI-only model), with its 95% percentile interval.

Architectures:
  wsi_tma         intermediate fusion (one-layer head)
  wsi_tma_joint   deep joint head (two layers)
  wsi_tma_early   early fusion (raw 2052-value concatenation)
  wsi_tma_late    late fusion (average of the two models' survival curves)

Run pathology_sweep.py and pathology_fusion_variants.py first: this script
reads the checkpoints they wrote to results/deep_models/wsi_tma_architectures/.
The late fusion architecture uses the wsi_only and tma_only checkpoints.

Paper: Notes S5 and S13 (mean Delta c between -0.017 and +0.029 over the three
seeds; every seed's 95% interval includes zero; 69 test patients, 13 events).
Output: results/deep_models/wsi_tma_bootstrap/bootstrap_summary.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from hancock_prognosis.config import ExperimentConfig
from hancock_prognosis.deep.utils.seed import set_seed, get_device
from hancock_prognosis.deep.utils.logging import setup_logging
from hancock_prognosis.deep.utils.io import load_run_config
from hancock_prognosis.data.splits import get_splits
from hancock_prognosis.data.preprocessing import build_feature_store
from hancock_prognosis.deep.feature_alignment import filter_ids_to_complete
from hancock_prognosis.deep.dataset import HANCOCKSurvivalDataset
from hancock_prognosis.deep.models.hancock_surv import HANCOCKSurv
from hancock_prognosis.deep.training.train import _collect_predictions
from hancock_prognosis.survival_metrics import concordance_index_fast
from hancock_prognosis.paths import results_dir

logger = logging.getLogger(__name__)

DIAG_OUT = results_dir("deep_models/wsi_tma_architectures")
OUTPUT_DIR = results_dir("deep_models/wsi_tma_bootstrap")
SEEDS = [42, 7, 123]
B = 500
BOOTSTRAP_SEED = 42

TOPOLOGY_LABELS = {
    "wsi_tma":       "A: Intermediate (1-FC)",
    "wsi_tma_joint": "B: Joint (2-FC deep)",
    "wsi_tma_early": "C: Early (raw concat)",
    "wsi_tma_late":  "D: Late (score-avg)",
}
TOPOLOGY_KEYS = ["wsi_tma", "wsi_tma_joint", "wsi_tma_early", "wsi_tma_late"]


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _run_inference(run_dir: Path, device: torch.device) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, list
]:
    """Load checkpoint, reproduce preprocessing, run test-set inference.

    Returns (events, durations, risk_scores, survival, ordered_test_ids).
    risk_scores = 1 − mean(survival) (higher = worse prognosis).
    """
    cfg = load_run_config(run_dir / "experiment_config.json")
    paths, mcfg = cfg.paths, cfg.model
    set_seed(mcfg.seed)

    train_ids, val_ids, test_ids = get_splits(
        paths.split_file,
        val_fraction=mcfg.val_fraction,
        val_seed=mcfg.val_split_seed,
    )
    store = build_feature_store(
        paths,
        train_ids=train_ids,
        n_time_bins=mcfg.n_time_bins,
        strict_baseline=mcfg.strict_baseline,
        use_tma_cell_density=mcfg.use_tma_cell_density,
        competing_risk=mcfg.competing_risk,
        target_kind=mcfg.target_kind,
        use_wsi_lymphnode=getattr(mcfg, "use_wsi_lymphnode", True),
        use_wsi_primary_tumor=getattr(mcfg, "use_wsi_primary_tumor", True),
        use_clinicopath=getattr(mcfg, "use_clinicopath", True),
        wsi_aggregation=getattr(mcfg, "wsi_aggregation", "mean"),
        tma_only=getattr(mcfg, "tma_only", False),
    )
    if store.bin_edges is not None:
        mcfg.n_time_bins = len(store.bin_edges) - 1

    test_ids_cc = filter_ids_to_complete(test_ids, store)
    test_ds = HANCOCKSurvivalDataset(store, test_ids_cc, complete_case=True)
    test_loader = DataLoader(test_ds, batch_size=mcfg.batch_size, shuffle=False)

    model = HANCOCKSurv.from_config(mcfg)
    ckpt = torch.load(run_dir / "checkpoints" / "best_model.pt",
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)

    events, durations, _bins, hazards, survival = _collect_predictions(
        model, test_loader, device
    )
    risk_scores = 1.0 - survival.mean(axis=1)
    return events, durations, risk_scores, survival, test_ids_cc


def _get_late_fusion_predictions(seed: int, device: torch.device) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, list
]:
    """Compute late fusion risk scores by averaging wsi_only + tma_only survival."""
    wsi_dir = DIAG_OUT / "wsi_only" / f"seed_{seed}"
    tma_dir = DIAG_OUT / "tma_only" / f"seed_{seed}"
    e_w, d_w, _, s_w, ids_w = _run_inference(wsi_dir, device)
    e_t, d_t, _, s_t, ids_t = _run_inference(tma_dir, device)

    if list(ids_w) != list(ids_t):
        raise AssertionError("Patient ordering differs between wsi_only and tma_only.")
    if not (np.array_equal(e_w, e_t) and np.allclose(d_w, d_t)):
        raise AssertionError("Targets differ between wsi_only and tma_only.")

    survival_late = 0.5 * s_w + 0.5 * s_t
    risk_late = 1.0 - survival_late.mean(axis=1)
    return e_w, d_w, risk_late, ids_w


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------

def paired_bootstrap_delta(
    events: np.ndarray,
    durations: np.ndarray,
    risk_fusion: np.ndarray,
    risk_wsi: np.ndarray,
    B: int = 500,
    base_seed: int = 42,
) -> np.ndarray:
    """B stratified bootstrap resamples, paired Δ = c_fusion − c_wsi."""
    event_idx = np.where(events == 1)[0]
    censor_idx = np.where(events == 0)[0]
    deltas = np.empty(B)

    for i in range(B):
        rng = np.random.default_rng(base_seed + i)
        boot_ev = rng.choice(event_idx, size=len(event_idx), replace=True)
        boot_cx = rng.choice(censor_idx, size=len(censor_idx), replace=True)
        idx = np.concatenate([boot_ev, boot_cx])

        c_f = concordance_index_fast(events[idx], durations[idx], risk_fusion[idx])
        c_w = concordance_index_fast(events[idx], durations[idx], risk_wsi[idx])
        deltas[i] = c_f - c_w

    return deltas


# ---------------------------------------------------------------------------
# Per-topology evaluation
# ---------------------------------------------------------------------------

def evaluate_topology(topology: str, device: torch.device) -> list[dict]:
    """Run paired bootstrap for all seeds of one fusion topology."""
    results = []
    for seed in SEEDS:
        logger.info("  [%s] seed=%d", topology, seed)
        wsi_dir = DIAG_OUT / "wsi_only" / f"seed_{seed}"
        events_w, durations_w, risk_wsi, _, ids_wsi = _run_inference(wsi_dir, device)

        if topology == "wsi_tma_late":
            events_f, durations_f, risk_fusion, ids_fusion = _get_late_fusion_predictions(
                seed, device
            )
            # Late fusion re-uses wsi_only as one of its two inputs; the ids
            # returned by _get_late_fusion_predictions equal ids_wsi by construction.
        else:
            fusion_dir = DIAG_OUT / topology / f"seed_{seed}"
            events_f, durations_f, risk_fusion, _, ids_fusion = _run_inference(
                fusion_dir, device
            )

        # Sanity: same test patients in the same order
        if list(ids_wsi) != list(ids_fusion):
            raise AssertionError(
                f"[{topology}, seed={seed}] patient ordering mismatch:\n"
                f"wsi_only: {ids_wsi[:5]}\nfusion:   {ids_fusion[:5]}"
            )
        if not (np.array_equal(events_w, events_f) and np.allclose(durations_w, durations_f)):
            raise AssertionError(f"[{topology}, seed={seed}] target arrays differ.")

        point_c_fusion = concordance_index_fast(events_f, durations_f, risk_fusion)
        point_c_wsi   = concordance_index_fast(events_w, durations_w, risk_wsi)
        point_delta   = point_c_fusion - point_c_wsi

        deltas = paired_bootstrap_delta(
            events_w, durations_w, risk_fusion, risk_wsi,
            B=B, base_seed=BOOTSTRAP_SEED,
        )
        lower = float(np.percentile(deltas, 2.5))
        upper = float(np.percentile(deltas, 97.5))
        mean_delta = float(deltas.mean())
        excludes_zero = (lower > 0) or (upper < 0)

        logger.info(
            "    point Δ=%.4f  bootstrap mean=%.4f  95%%CI=[%.4f, %.4f]  excl0=%s",
            point_delta, mean_delta, lower, upper, excludes_zero,
        )

        results.append({
            "topology": topology,
            "seed": seed,
            "point_c_fusion": float(point_c_fusion),
            "point_c_wsi": float(point_c_wsi),
            "point_delta": float(point_delta),
            "boot_mean_delta": mean_delta,
            "ci_lower": lower,
            "ci_upper": upper,
            "excludes_zero": excludes_zero,
            "boot_values": deltas.tolist(),
            "n_test": int(len(ids_wsi)),
            "n_events": int(events_w.sum()),
        })

    return results


def pool_seeds(seed_results: list[dict]) -> dict:
    """Average per-seed stats across seeds."""
    return {
        "topology": seed_results[0]["topology"],
        "seed": "Pool",
        "point_delta": float(np.mean([r["point_delta"] for r in seed_results])),
        "boot_mean_delta": float(np.mean([r["boot_mean_delta"] for r in seed_results])),
        "ci_lower": float(np.mean([r["ci_lower"] for r in seed_results])),
        "ci_upper": float(np.mean([r["ci_upper"] for r in seed_results])),
        "excludes_zero": (float(np.mean([r["ci_lower"] for r in seed_results])) > 0)
                          or (float(np.mean([r["ci_upper"] for r in seed_results])) < 0),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    setup_logging(log_file=str(OUTPUT_DIR / "bootstrap.log"))
    logger.info("Paired bootstrap of the WSI+TMA change in concordance index (B=%d)", B)

    device = get_device("cpu")

    all_per_seed: list[dict] = []
    all_results_by_topology: dict[str, list[dict]] = {}
    pooled_list: list[dict] = []

    for topo in TOPOLOGY_KEYS:
        logger.info("=== Topology: %s ===", topo)
        seed_results = evaluate_topology(topo, device)
        all_results_by_topology[topo] = seed_results
        all_per_seed.extend(seed_results)
        p = pool_seeds(seed_results)
        pooled_list.append(p)

    # --- Print per-seed table ---
    print("\n" + "=" * 90)
    print(f"{'Topology':<28} {'Seed':>5} {'MeanΔ':>9} {'CI lo':>9} {'CI hi':>9} {'Excl0':>6}")
    print("-" * 90)
    for r in all_per_seed:
        delta_key = "boot_mean_delta" if "boot_mean_delta" in r else "point_delta"
        excl = "YES" if r["excludes_zero"] else "NO"
        print(f"{TOPOLOGY_LABELS[r['topology']]:<28} {r['seed']:>5} "
              f"{r[delta_key]:>+9.4f} {r['ci_lower']:>+9.4f} {r['ci_upper']:>+9.4f} {excl:>6}")
    print("-" * 90)
    for p in pooled_list:
        excl = "YES" if p["excludes_zero"] else "NO"
        print(f"{TOPOLOGY_LABELS[p['topology']]:<28} {'Pool':>5} "
              f"{p['boot_mean_delta']:>+9.4f} {p['ci_lower']:>+9.4f} {p['ci_upper']:>+9.4f} {excl:>6}")
    print("=" * 90)

    # --- Save JSON ---
    summary = {
        "per_seed": [
            {k: v for k, v in r.items() if k != "boot_values"} for r in all_per_seed
        ],
        "pooled": pooled_list,
    }
    (OUTPUT_DIR / "bootstrap_summary.json").write_text(json.dumps(summary, indent=2))

    print("\nBootstrap complete")


if __name__ == "__main__":
    main()
