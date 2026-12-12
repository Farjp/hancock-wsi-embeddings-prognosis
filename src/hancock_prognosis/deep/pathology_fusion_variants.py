"""Two further fusion architectures for WSI and tissue-microarray inputs (323 patients).

Same 323 patients (254 training, 69 test), seeds and inputs as
pathology_sweep.py, which trains the intermediate fusion model (wsi_tma:
one encoder per input, concatenated, one-layer head). This script trains two
more architectures:

  - wsi_tma_early : the raw inputs are concatenated (no encoder) and passed to a
                    two-layer head. Input size 1024 + 1024 + 4 = 2052; head with
                    two layers of width 64.
  - wsi_tma_joint : one encoder per input (as in pathology_sweep.py), the 96
                    encoded values concatenated, and a two-layer head of width 64.

Run pathology_sweep.py first: it trains the wsi_tma model compared here and
writes the rows of sweep.tsv that this script appends to.

Paper: Note S5 (standard deviation of the test concordance index over the three
seeds: 0.136 for the early fusion model).
Output: results/deep_models/wsi_tma_architectures/sweep.tsv (rows appended) and one
folder per condition and seed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from hancock_prognosis.paths import REPO_ROOT, both_slides_split_file, results_dir

PY = sys.executable
ROOT = REPO_ROOT
OUT = results_dir("deep_models/wsi_tma_architectures")
TSV = OUT / "sweep.tsv"
MATCHED_SPLIT = both_slides_split_file()  # the 323 patients with both slide types

SEEDS = [42, 7, 123]

# Common Adam / regularization settings (as in pathology_sweep.py).
COMMON_REG = [
    "--encoder-dropout", "0.5",
    "--fusion-dropout", "0.5",
    "--weight-decay", "1e-3",
    "--patience", "10",
]

# Two new fusion variants. Each list is appended to the train_run
# command. Both run on the matched pathology cohort with --tma-only
# (clinicopath restricted to the 4 TMA columns, both WSI modalities on)
# and --strict-baseline.
CONDITIONS = [
    ("wsi_tma_early", [
        "--strict-baseline", "--tma-only",
        # Identity passthrough → raw-feature concat at fusion.
        "--encoder-n-layers", "0",
        # 2-layer joint head on the 2052-d concat.
        "--fusion-hidden-dim", "64",
        "--fusion-n-layers", "2",
        # encoder_hidden / encoder_output are unused when n_layers=0,
        # but pass them anyway so experiment_config.json stays explicit.
        "--encoder-hidden-dim", "64",
        "--encoder-output-dim", "32",
    ]),
    ("wsi_tma_joint", [
        "--strict-baseline", "--tma-only",
        # Per-modality encoders as in pathology_sweep.py.
        "--encoder-hidden-dim", "64",
        "--encoder-output-dim", "32",
        "--encoder-n-layers", "1",
        # Deeper joint head over concatenated latents (96 → 64 → ...).
        "--fusion-hidden-dim", "64",
        "--fusion-n-layers", "2",
    ]),
]


def run_one(condition: str, seed: int, cond_flags: list[str]) -> dict:
    rdir = OUT / condition / f"seed_{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = (
        [PY, "-m", "hancock_prognosis.deep.train_run",
         "--config", "configs/css.json",
         "--split-file", str(MATCHED_SPLIT.relative_to(ROOT)),
         "--output-dir", str(rdir),
         "--seed", str(seed),
         "--device", "cpu"]
        + cond_flags + COMMON_REG
    )
    print(f"\n=== {condition} | seed={seed} ===\n  {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print("TRAIN FAILED:\n", r.stdout[-2000:], r.stderr[-2000:])
        return {"condition": condition, "seed": seed, "status": "crash"}
    cmd_e = [PY, "-m", "hancock_prognosis.deep.evaluate_run", "--output-dir", str(rdir)]
    r2 = subprocess.run(cmd_e, cwd=ROOT, capture_output=True, text=True)
    if r2.returncode != 0:
        print("EVAL FAILED:\n", r2.stdout[-2000:], r2.stderr[-2000:])
        return {"condition": condition, "seed": seed, "status": "eval_crash"}
    elapsed = time.time() - t0

    hist = json.loads((rdir / "training_history.json").read_text())
    test = json.loads((rdir / "test_metrics.json").read_text())
    best_val_c = max(hist["val_c_index"]) if hist.get("val_c_index") else float("nan")
    best_val_ibs = min(hist["val_ibs"]) if hist.get("val_ibs") else float("nan")
    n_epochs = len(hist["train_loss"])

    return {
        "condition": condition,
        "seed": seed,
        "status": "ok",
        "test_c": test["c_index"],
        "test_auc": test.get("mean_td_auc", float("nan")),
        "test_ibs": test["ibs"],
        "best_val_c": best_val_c,
        "best_val_ibs": best_val_ibs,
        "gap": best_val_c - test["c_index"],
        "n_epochs": n_epochs,
        "elapsed_s": round(elapsed, 1),
    }


def main():
    only = [a for a in sys.argv[1:] if not a.startswith("-")]

    header = [
        "condition", "seed", "status",
        "test_c", "test_auc", "test_ibs",
        "best_val_c", "best_val_ibs", "gap", "n_epochs",
        "elapsed_s",
    ]
    if not TSV.exists():
        TSV.write_text("\t".join(header) + "\n")

    for condition, cond_flags in CONDITIONS:
        if only and condition not in only:
            continue
        for seed in SEEDS:
            row = run_one(condition, seed, cond_flags)
            line = "\t".join(str(row.get(h, "")) for h in header)
            with TSV.open("a") as f:
                f.write(line + "\n")
            print(line)

    print(f"\nWrote {TSV}")


if __name__ == "__main__":
    main()
