"""Locations inside the repository, and the configuration of the two endpoints.

Every module finds its inputs and writes its outputs through this file, so the
analyses run from any working directory once the HANCOCK data are in data/
(see data/README.md).
"""
from __future__ import annotations

import os
from pathlib import Path

from hancock_prognosis.config import ExperimentConfig

REPO_ROOT = Path(os.environ.get("HANCOCK_PROGNOSIS_ROOT",
                                Path(__file__).resolve().parents[2]))
DATA_DIR = REPO_ROOT / "data"
CONFIG_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

# The three random training samples of the paper (seeds of the validation split).
SEEDS = [42, 7, 123]

_ENDPOINT_FILES = {"css": "css.json", "recurrence": "recurrence.json"}


def results_dir(name: str) -> Path:
    """Folder for one module's outputs, created if missing."""
    path = RESULTS_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(endpoint: str = "css") -> ExperimentConfig:
    """Configuration for cancer-specific survival ("css") or disease-only
    recurrence ("recurrence"), with every data path made absolute."""
    cfg = ExperimentConfig.from_config_json(str(CONFIG_DIR / _ENDPOINT_FILES[endpoint]))
    if endpoint == "recurrence":
        cfg.model.target_kind = "rfs_disease"
    for attr in vars(cfg.paths):
        val = getattr(cfg.paths, attr)
        if isinstance(val, str) and not Path(val).is_absolute():
            # abspath, not resolve: data/ may hold symbolic links to the download
            setattr(cfg.paths, attr, os.path.abspath(REPO_ROOT / val))
    return cfg


def both_slides_split_file() -> Path:
    """Split file of the 323 patients who have both a lymph-node and a
    primary-tumor slide (254 training, 69 test patients of the HANCOCK split).

    Built from the data on first use and written to results/splits/. All 323
    patients also have tissue-microarray data.
    """
    import json

    from hancock_prognosis.data.preprocessing import (load_wsi_h5_paths,
                                                      load_wsi_primary_tumor_paths)

    out = results_dir("splits") / "dataset_split_both_slides.json"
    if out.exists():
        return out
    cfg = load_config("css")
    records = json.loads(Path(cfg.paths.split_file).read_text())
    ln = load_wsi_h5_paths(Path(cfg.paths.wsi_lymphnode_dir))
    pt = load_wsi_primary_tumor_paths(Path(cfg.paths.wsi_primary_tumor_dir))
    both = [{"patient_id": r["patient_id"], "dataset": r["dataset"]}
            for r in records if r["patient_id"] in ln and r["patient_id"] in pt]
    if len(both) != 323:
        raise RuntimeError(f"expected 323 patients with both slide types, found {len(both)}")
    out.write_text(json.dumps(both, indent=2))
    return out
