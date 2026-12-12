"""Train one deep survival model (the networks of Supplementary Notes S4, S5 and S6).

Usage
-----
    python -m hancock_prognosis.deep.train_run --config configs/css.json --output-dir DIR [flags]

If no config JSON is provided the defaults from ``hancock_prognosis.config`` are
used. Command-line flags override the corresponding config values. Paths in the
config are relative to the repository root. The run writes its configuration,
training history, log and best checkpoint to ``--output-dir``; score it with
``hancock_prognosis.deep.evaluate_run``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from hancock_prognosis.config import ExperimentConfig, PathConfig, ModelConfig
from hancock_prognosis.deep.utils.seed import set_seed, get_device
from hancock_prognosis.deep.utils.logging import setup_logging
from hancock_prognosis.deep.utils.io import (
    save_json, ensure_dir, absolute_paths, repo_relative_paths, resolve_path)
from hancock_prognosis.data.splits import get_splits
from hancock_prognosis.data.preprocessing import build_feature_store
from hancock_prognosis.deep.feature_alignment import report_alignment, filter_ids_to_complete
from hancock_prognosis.deep.dataset import build_dataloaders
from hancock_prognosis.deep.models.hancock_surv import HANCOCKSurv
from hancock_prognosis.deep.training.train import Trainer

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train HANCOCK survival model")
    p.add_argument("--config", type=str, default=None,
                   help="Path to config JSON (paths and/or model overrides).")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Results output directory.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--strict-baseline", action="store_true", default=None,
                   help="Drop adjuvant-therapy columns; use only diagnosis-time features.")
    p.add_argument("--split-file", type=str, default=None,
                   help="Override the train/test split JSON path (default: from config).")
    p.add_argument("--target-kind", choices=["os", "rfs"], default=None,
                   help="Survival endpoint: os (default, cancer-specific survival) or rfs.")
    p.add_argument("--complete-case", choices=["true", "false"], default=None,
                   help="If true (default), drop patients missing any modality. "
                        "If false, keep all patients with valid targets and emit "
                        "per-modality availability masks (use --fusion-type masked).")
    p.add_argument("--clinical-only", action="store_true", default=None,
                   help="Skip both WSI modalities; train on the full clinicopath cohort.")
    p.add_argument("--fusion-type", choices=["concat", "masked"], default=None,
                   help="Fusion strategy. 'concat' (default) is legacy; "
                        "'masked' is gated sum-fusion that respects per-modality masks.")
    p.add_argument("--wsi-aggregation", choices=["mean", "attention_mil"], default=None,
                   help="WSI aggregation: 'mean' (default, mean-pool patch embeddings) "
                        "or 'attention_mil' (gated attention MIL with K=256 sampled patches).")
    p.add_argument("--wsi-only", action="store_true", default=None,
                   help="Disable clinicopath; train on WSI modalities only.")
    p.add_argument("--no-tma", action="store_true", default=None,
                   help="Disable TMA cell-density columns on the clinicopath frame.")
    p.add_argument("--tma-only", action="store_true", default=None,
                   help="Restrict clinicopath features to ONLY the TMA cell-density "
                        "columns (tissue-microarray model). --strict-baseline does not "
                        "change that feature set, since adjuvant columns are filtered out.")
    p.add_argument("--encoder-hidden-dim", type=int, default=None)
    p.add_argument("--encoder-output-dim", type=int, default=None)
    p.add_argument("--encoder-n-layers", type=int, default=None)
    p.add_argument("--encoder-dropout", type=float, default=None)
    p.add_argument("--fusion-hidden-dim", type=int, default=None)
    p.add_argument("--fusion-n-layers", type=int, default=None)
    p.add_argument("--fusion-dropout", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--loss", choices=["discrete_nll"], default=None,
                   help="Loss / head: discrete-time negative log-likelihood (the only option).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # --- Config ---
    if args.config is not None:
        cfg = ExperimentConfig.from_config_json(resolve_path(args.config))
    else:
        cfg = ExperimentConfig()
    cfg = absolute_paths(cfg)  # data paths relative to the repository root

    # CLI overrides
    if args.output_dir:
        cfg.paths.output_dir = args.output_dir
    if args.seed is not None:
        cfg.model.seed = args.seed
    if args.epochs is not None:
        cfg.model.max_epochs = args.epochs
    if args.batch_size is not None:
        cfg.model.batch_size = args.batch_size
    if args.lr is not None:
        cfg.model.lr = args.lr
    if args.device is not None:
        cfg.model.device = args.device
    if args.strict_baseline:
        cfg.model.strict_baseline = True
    if args.split_file is not None:
        cfg.paths.split_file = resolve_path(args.split_file)
    if args.target_kind is not None:
        cfg.model.target_kind = args.target_kind
    if args.complete_case is not None:
        cfg.model.complete_case = (args.complete_case == "true")
    if args.clinical_only:
        cfg.model.use_wsi_lymphnode = False
        cfg.model.use_wsi_primary_tumor = False
    if args.fusion_type is not None:
        cfg.model.fusion_type = args.fusion_type
    if args.wsi_aggregation is not None:
        cfg.model.wsi_aggregation = args.wsi_aggregation
    if args.wsi_only:
        cfg.model.use_clinicopath = False
    if args.no_tma:
        cfg.model.use_tma_cell_density = False
    if args.tma_only:
        cfg.model.tma_only = True
        cfg.model.use_tma_cell_density = True
    if args.encoder_hidden_dim is not None:
        cfg.model.encoder_hidden_dim = args.encoder_hidden_dim
    if args.encoder_output_dim is not None:
        cfg.model.encoder_output_dim = args.encoder_output_dim
    if args.encoder_n_layers is not None:
        cfg.model.encoder_n_layers = args.encoder_n_layers
    if args.encoder_dropout is not None:
        cfg.model.encoder_dropout = args.encoder_dropout
    if args.fusion_hidden_dim is not None:
        cfg.model.fusion_hidden_dim = args.fusion_hidden_dim
    if args.fusion_n_layers is not None:
        cfg.model.fusion_n_layers = args.fusion_n_layers
    if args.fusion_dropout is not None:
        cfg.model.fusion_dropout = args.fusion_dropout
    if args.weight_decay is not None:
        cfg.model.weight_decay = args.weight_decay
    if args.patience is not None:
        cfg.model.patience = args.patience
    if args.loss is not None:
        cfg.model.loss = args.loss

    # --- Setup ---
    output_dir = ensure_dir(cfg.paths.output_dir)
    setup_logging(log_file=str(output_dir / "train.log"))
    set_seed(cfg.model.seed)
    device = get_device(cfg.model.device)
    logger.info("Device: %s", device)
    logger.info("Experiment: %s", cfg.experiment_name)

    # --- Splits ---
    train_ids, val_ids, test_ids = get_splits(
        cfg.paths.split_file,
        val_fraction=cfg.model.val_fraction,
        val_seed=cfg.model.val_split_seed,
    )

    # --- Features ---
    store = build_feature_store(
        cfg.paths,
        train_ids=train_ids,
        n_time_bins=cfg.model.n_time_bins,
        strict_baseline=cfg.model.strict_baseline,
        use_tma_cell_density=cfg.model.use_tma_cell_density,
        competing_risk=cfg.model.competing_risk,
        target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=cfg.model.use_wsi_lymphnode,
        use_wsi_primary_tumor=cfg.model.use_wsi_primary_tumor,
        use_clinicopath=cfg.model.use_clinicopath,
        wsi_aggregation=cfg.model.wsi_aggregation,
        tma_only=cfg.model.tma_only,
    )
    logger.info(
        "target_kind=%s strict_baseline=%s use_tma_cell_density=%s tma_only=%s "
        "competing_risk=%s complete_case=%s use_wsi_ln=%s use_wsi_pt=%s "
        "use_clinicopath=%s fusion_type=%s wsi_aggregation=%s loss=%s",
        cfg.model.target_kind, cfg.model.strict_baseline,
        cfg.model.use_tma_cell_density, cfg.model.tma_only,
        cfg.model.competing_risk,
        cfg.model.complete_case, cfg.model.use_wsi_lymphnode,
        cfg.model.use_wsi_primary_tumor, cfg.model.use_clinicopath,
        cfg.model.fusion_type, cfg.model.wsi_aggregation, cfg.model.loss,
    )

    # --- Alignment report (mandatory) ---
    report_alignment(store, train_ids, val_ids, test_ids)

    # --- Filter to complete cases (or keep all targets-valid patients) ---
    if cfg.model.complete_case:
        train_ids_cc = filter_ids_to_complete(train_ids, store)
        val_ids_cc = filter_ids_to_complete(val_ids, store)
        test_ids_cc = filter_ids_to_complete(test_ids, store)
    else:
        # Keep every patient with a valid survival target. Missing modalities
        # are zero-filled in the dataset and disambiguated by the mask channel.
        target_ids = set(store.targets.index) if store.targets is not None else set()
        train_ids_cc = [pid for pid in train_ids if pid in target_ids]
        val_ids_cc = [pid for pid in val_ids if pid in target_ids]
        test_ids_cc = [pid for pid in test_ids if pid in target_ids]
        logger.info(
            "complete_case=False: kept %d / %d / %d (train/val/test) "
            "patients with valid targets (vs. complete-case which would keep "
            "%d / %d / %d).",
            len(train_ids_cc), len(val_ids_cc), len(test_ids_cc),
            len(filter_ids_to_complete(train_ids, store)),
            len(filter_ids_to_complete(val_ids, store)),
            len(filter_ids_to_complete(test_ids, store)),
        )

    if len(train_ids_cc) == 0:
        logger.error("No training patients after filtering. Aborting.")
        sys.exit(1)

    # --- Update model config with actual dimensions ---
    cfg.model.clinicopathological_input_dim = store.n_clinicopathological
    cfg.model.wsi_lymphnode_dim = store.n_wsi_lymphnode
    cfg.model.wsi_primary_tumor_dim = store.n_wsi_primary_tumor

    # Adjust n_time_bins to actual bin count
    if store.bin_edges is not None:
        actual_bins = len(store.bin_edges) - 1
        if actual_bins != cfg.model.n_time_bins:
            logger.info(
                "Adjusting n_time_bins: %d -> %d (from quantile binning).",
                cfg.model.n_time_bins, actual_bins,
            )
            cfg.model.n_time_bins = actual_bins

    # Log final dimensions
    logger.info(
        "Input dims — clinicopath=%d  wsi_ln=%d  wsi_pt=%d  time_bins=%d",
        cfg.model.clinicopathological_input_dim,
        cfg.model.wsi_lymphnode_dim,
        cfg.model.wsi_primary_tumor_dim,
        cfg.model.n_time_bins,
    )

    # Save config
    repo_relative_paths(cfg).to_json(str(output_dir / "experiment_config.json"))

    # --- DataLoaders ---
    loaders = build_dataloaders(
        store, train_ids_cc, val_ids_cc, test_ids_cc,
        batch_size=cfg.model.batch_size,
        complete_case=cfg.model.complete_case,
    )

    # --- Model ---
    model = HANCOCKSurv.from_config(cfg.model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model parameters: %d", n_params)
    logger.info("Model architecture:\n%s", model)

    # --- Train ---
    trainer = Trainer(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        lr=cfg.model.lr,
        weight_decay=cfg.model.weight_decay,
        max_epochs=cfg.model.max_epochs,
        patience=cfg.model.patience,
        device=device,
        checkpoint_dir=str(output_dir / "checkpoints"),
        bin_edges=store.bin_edges,
        loss=cfg.model.loss,
    )

    history = trainer.fit()
    save_json(history, str(output_dir / "training_history.json"))

    # --- Load best & evaluate on val ---
    trainer.load_best()
    logger.info("Training complete. Run scripts/evaluate.py for test-set results.")


if __name__ == "__main__":
    main()
