"""Late fusion of the WSI-only and tissue-microarray-only models (323 patients).

Late fusion trains one model per input and combines their predictions. This
script takes the wsi_only and tma_only models that pathology_sweep.py trained on
the 323 patients with both slide types, predicts the 69 test patients with
both, and averages the two survival curves at every time bin:
    S_late(t) = 0.5 * S_wsi(t) + 0.5 * S_tma(t)
The concordance index uses the risk score 1 - S_late(t_max); the integrated
Brier score uses the whole averaged curve. Both models share the training
patients, so their time bins and the order of the test patients are the same;
the script checks both before combining.

Run pathology_sweep.py first: it needs the wsi_only and tma_only checkpoints of
each seed.

Paper: Note S5 (late fusion, score averaging, among the four architectures).
Output: results/deep_models/wsi_tma_architectures/sweep.tsv (rows appended) and
wsi_tma_late/seed_<n>/ with test_metrics.json and fusion_meta.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from hancock_prognosis.config import ExperimentConfig
from hancock_prognosis.deep.utils.seed import set_seed, get_device
from hancock_prognosis.deep.utils.io import save_json, load_run_config
from hancock_prognosis.data.splits import get_splits
from hancock_prognosis.data.preprocessing import build_feature_store
from hancock_prognosis.deep.feature_alignment import filter_ids_to_complete
from hancock_prognosis.deep.dataset import HANCOCKSurvivalDataset
from hancock_prognosis.deep.models.hancock_surv import HANCOCKSurv
from hancock_prognosis.deep.training.train import _collect_predictions
from hancock_prognosis.survival_metrics import evaluate_survival
from hancock_prognosis.paths import REPO_ROOT, results_dir

ROOT = REPO_ROOT
OUT = results_dir("deep_models/wsi_tma_architectures")
TSV = OUT / "sweep.tsv"
SEEDS = [42, 7, 123]


def run_inference(
    run_dir: Path, device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """Load a trained model + reproduce its preprocessing, run on test set.

    Returns (events, durations, survival, bin_edges, ordered_test_ids).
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

    if getattr(mcfg, "complete_case", True):
        test_ids_cc = filter_ids_to_complete(test_ids, store)
    else:
        target_ids = set(store.targets.index) if store.targets is not None else set()
        test_ids_cc = [pid for pid in test_ids if pid in target_ids]

    if store.bin_edges is not None:
        mcfg.n_time_bins = len(store.bin_edges) - 1

    test_ds = HANCOCKSurvivalDataset(
        store, test_ids_cc,
        complete_case=getattr(mcfg, "complete_case", True),
    )
    test_loader = DataLoader(test_ds, batch_size=mcfg.batch_size, shuffle=False)

    model = HANCOCKSurv.from_config(mcfg)
    ckpt = torch.load(run_dir / "checkpoints" / "best_model.pt",
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)

    events, durations, _bins, _hazards, survival = _collect_predictions(
        model, test_loader, device,
    )
    return events, durations, survival, store.bin_edges, test_ids_cc


def fuse_seed(seed: int, device: torch.device, alpha: float = 0.5) -> dict:
    wsi_dir = OUT / "wsi_only" / f"seed_{seed}"
    tma_dir = OUT / "tma_only" / f"seed_{seed}"
    if not (wsi_dir / "checkpoints" / "best_model.pt").exists():
        return {"condition": "wsi_tma_late", "seed": seed, "status": "missing_wsi_ckpt"}
    if not (tma_dir / "checkpoints" / "best_model.pt").exists():
        return {"condition": "wsi_tma_late", "seed": seed, "status": "missing_tma_ckpt"}

    e_w, d_w, s_w, be_w, ids_w = run_inference(wsi_dir, device)
    e_t, d_t, s_t, be_t, ids_t = run_inference(tma_dir, device)

    # Assert the two streams describe the same patients in the same order
    # and share bin edges (true by construction on the matched split, but
    # safer to verify than assume).
    if list(ids_w) != list(ids_t):
        raise AssertionError(
            "Patient ordering differs between wsi_only and tma_only inference; "
            "cannot do a paired fusion. ids_w[0:5]={}, ids_t[0:5]={}".format(
                ids_w[:5], ids_t[:5]
            )
        )
    if not np.allclose(be_w, be_t):
        raise AssertionError(
            "Bin edges differ between wsi_only and tma_only — survival curves "
            "are not on the same time grid."
        )
    if not (np.array_equal(e_w, e_t) and np.allclose(d_w, d_t)):
        raise AssertionError("Targets differ between the two streams.")

    survival_late = alpha * s_w + (1.0 - alpha) * s_t
    # Recover hazards from survival (only for the evaluate_survival API
    # that wants both — IBS uses survival, td-AUC uses survival, c-index
    # uses 1 - survival[:, -1]).
    hazards_late = np.zeros_like(survival_late)
    surv_prev = np.ones_like(survival_late[:, 0])
    for j in range(survival_late.shape[1]):
        hazards_late[:, j] = 1.0 - survival_late[:, j] / np.clip(surv_prev, 1e-12, None)
        surv_prev = survival_late[:, j]

    metrics = evaluate_survival(e_w, d_w, hazards_late, survival_late, be_w)
    print(f"[seed={seed}] late c={metrics['c_index']:.4f}  "
          f"ibs={metrics['ibs']:.4f}  td_auc={metrics.get('mean_td_auc', float('nan')):.4f}")

    rdir = OUT / "wsi_tma_late" / f"seed_{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    save_json(metrics, str(rdir / "test_metrics.json"))
    (rdir / "fusion_meta.json").write_text(json.dumps({
        "alpha_wsi": alpha,
        "rule": "average_survival",
        "n_test": int(len(ids_w)),
        "n_time_bins": int(survival_late.shape[1]),
        "wsi_run": str(wsi_dir.relative_to(ROOT)),
        "tma_run": str(tma_dir.relative_to(ROOT)),
    }, indent=2))

    return {
        "condition": "wsi_tma_late",
        "seed": seed,
        "status": "ok",
        "test_c": metrics["c_index"],
        "test_auc": metrics.get("mean_td_auc", float("nan")),
        "test_ibs": metrics["ibs"],
        # No training -> no val curve. Leave best_val/gap blank in the TSV.
        "best_val_c": "",
        "best_val_ibs": "",
        "gap": "",
        "n_epochs": 0,
        "elapsed_s": "",
    }


def main():
    device = get_device("cpu")
    rows = [fuse_seed(s, device) for s in SEEDS]

    header = [
        "condition", "seed", "status",
        "test_c", "test_auc", "test_ibs",
        "best_val_c", "best_val_ibs", "gap", "n_epochs",
        "elapsed_s",
    ]
    if not TSV.exists():
        TSV.write_text("\t".join(header) + "\n")
    with TSV.open("a") as f:
        for row in rows:
            f.write("\t".join(str(row.get(h, "")) for h in header) + "\n")

    print(f"\nAppended {len(rows)} late-fusion rows to {TSV}")


if __name__ == "__main__":
    main()
