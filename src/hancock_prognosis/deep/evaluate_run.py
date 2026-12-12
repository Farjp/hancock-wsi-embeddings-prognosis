"""Evaluate a trained deep survival model on the held-out test patients.

Usage
-----
    python -m hancock_prognosis.deep.evaluate_run --output-dir DIR

Loads the best checkpoint of the run in DIR (written by
``hancock_prognosis.deep.train_run``) and computes the concordance index,
time-dependent AUC and integrated Brier score. Writes ``test_metrics.json``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from hancock_prognosis.config import ExperimentConfig, PathConfig, ModelConfig
from hancock_prognosis.deep.utils.seed import set_seed, get_device
from hancock_prognosis.deep.utils.logging import setup_logging
from hancock_prognosis.deep.utils.io import save_json, load_json, load_run_config
from hancock_prognosis.data.splits import get_splits
from hancock_prognosis.data.preprocessing import build_feature_store
from hancock_prognosis.deep.feature_alignment import filter_ids_to_complete
from hancock_prognosis.deep.dataset import build_dataloaders
from hancock_prognosis.deep.models.hancock_surv import HANCOCKSurv
from hancock_prognosis.deep.training.evaluate import evaluate_model

import torch

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate HANCOCK survival model")
    p.add_argument("--output-dir", type=str, default="./results",
                   help="Directory containing checkpoints and config.")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    setup_logging(log_file=str(output_dir / "evaluate.log"))

    # Load experiment config
    config_path = output_dir / "experiment_config.json"
    if not config_path.exists():
        logger.error("No experiment_config.json found in %s. Train first.", output_dir)
        sys.exit(1)

    cfg = load_run_config(config_path)
    paths = cfg.paths
    model_cfg = cfg.model

    set_seed(model_cfg.seed)
    device = get_device(args.device)

    # Splits
    train_ids, val_ids, test_ids = get_splits(
        paths.split_file,
        val_fraction=model_cfg.val_fraction,
        val_seed=model_cfg.val_split_seed,
    )

    # Features (must match training-time preprocessing)
    store = build_feature_store(
        paths,
        train_ids=train_ids,
        n_time_bins=model_cfg.n_time_bins,
        strict_baseline=model_cfg.strict_baseline,
        use_tma_cell_density=model_cfg.use_tma_cell_density,
        competing_risk=model_cfg.competing_risk,
        target_kind=model_cfg.target_kind,
        use_wsi_lymphnode=getattr(model_cfg, "use_wsi_lymphnode", True),
        use_wsi_primary_tumor=getattr(model_cfg, "use_wsi_primary_tumor", True),
        use_clinicopath=getattr(model_cfg, "use_clinicopath", True),
        wsi_aggregation=getattr(model_cfg, "wsi_aggregation", "mean"),
        tma_only=getattr(model_cfg, "tma_only", False),
    )

    # Test cohort (match training-time policy)
    if getattr(model_cfg, "complete_case", True):
        test_ids_cc = filter_ids_to_complete(test_ids, store)
        logger.info("Test set: %d complete-case patients.", len(test_ids_cc))
    else:
        target_ids = set(store.targets.index) if store.targets is not None else set()
        test_ids_cc = [pid for pid in test_ids if pid in target_ids]
        logger.info(
            "Test set (complete_case=False): %d patients with valid targets.",
            len(test_ids_cc),
        )

    # Adjust n_time_bins
    if store.bin_edges is not None:
        model_cfg.n_time_bins = len(store.bin_edges) - 1

    # DataLoader (test only)
    from hancock_prognosis.deep.dataset import HANCOCKSurvivalDataset
    from torch.utils.data import DataLoader

    test_ds = HANCOCKSurvivalDataset(
        store, test_ids_cc,
        complete_case=getattr(model_cfg, "complete_case", True),
    )
    test_loader = DataLoader(test_ds, batch_size=model_cfg.batch_size, shuffle=False)

    # Model
    model = HANCOCKSurv.from_config(model_cfg)
    ckpt_path = output_dir / "checkpoints" / "best_model.pt"
    if not ckpt_path.exists():
        logger.error("Checkpoint not found: %s", ckpt_path)
        sys.exit(1)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)

    # Evaluate
    metrics = evaluate_model(model, test_loader, device, store.bin_edges)
    save_json(metrics, str(output_dir / "test_metrics.json"))

    print("\n" + "=" * 50)
    print("  FINAL TEST RESULTS")
    print("=" * 50)
    for k, v in metrics.items():
        print(f"  {k:>20s}: {v:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
