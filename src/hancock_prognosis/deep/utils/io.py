"""I/O and serialization helpers.

Paths of a run are stored relative to the repository root, so that the saved
configuration of a run holds no machine-specific path.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict

from hancock_prognosis.config import ExperimentConfig, PathConfig
from hancock_prognosis.paths import REPO_ROOT

logger = logging.getLogger(__name__)


def resolve_path(path: str | Path) -> str:
    """Absolute path: a relative one is taken relative to the repository root."""
    p = Path(path)
    return os.path.abspath(p if p.is_absolute() else REPO_ROOT / p)


def absolute_paths(cfg: ExperimentConfig) -> ExperimentConfig:
    """Copy of ``cfg`` whose data paths are absolute (relative to the repository root)."""
    paths = PathConfig(**{k: resolve_path(v) for k, v in vars(cfg.paths).items()})
    return dataclasses.replace(cfg, paths=paths)


def repo_relative_paths(cfg: ExperimentConfig) -> ExperimentConfig:
    """Copy of ``cfg`` whose paths inside the repository are relative to its root."""
    def rel(value: str) -> str:
        p = Path(value)
        try:
            return str(Path(os.path.abspath(p)).relative_to(REPO_ROOT)) if p.is_absolute() else value
        except ValueError:
            return value

    paths = PathConfig(**{k: rel(v) for k, v in vars(cfg.paths).items()})
    return dataclasses.replace(cfg, paths=paths)


def load_run_config(path: str | Path) -> ExperimentConfig:
    """Load the ``experiment_config.json`` saved by a training run, with absolute data paths."""
    return absolute_paths(ExperimentConfig.from_json(str(path)))


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Write a dict to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info("Saved JSON: %s", path)


def load_json(path: str | Path) -> Dict[str, Any]:
    """Load a JSON file to a dict."""
    with open(path, "r") as f:
        return json.load(f)


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist, return as Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
