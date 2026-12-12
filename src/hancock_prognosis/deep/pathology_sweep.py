"""Deep models on WSI and tissue-microarray inputs, in the 323 patients with both slide types.

Tests whether tissue-microarray cell densities add to WSI embeddings. Every
model uses only the 323 patients with a lymph-node slide, a primary-tumor slide
and tissue-microarray data (254 training and 69 test patients, 13 test events),
and no Clin+Path variables. Seeds 42, 7 and 123. Three conditions, each trained
with the fixed deep-network configuration of Note S4:
  - wsi_only   : WSI embeddings only (lymph-node and primary-tumor slides,
                 mean-pooled UNI features)
  - tma_only   : the four CD3 and CD8 cell densities only
  - wsi_tma    : both inputs, one encoder per input, concatenated, one-layer head
                 (intermediate fusion)
The other fusion architectures are in pathology_fusion_variants.py and
pathology_late_fusion.py.

Paper: Note S5 (standard deviation of the test concordance index over the three
seeds: 0.024 for the WSI-only model).
Output: results/deep_models/wsi_tma_architectures/sweep.tsv (one row per
condition and seed) and one folder per condition and seed.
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

SEEDS = [42, 7, 123]

# Fixed deep-network configuration of Note S4.
FIXED_CONFIG_FLAGS = [
    "--encoder-hidden-dim", "64",
    "--encoder-output-dim", "32",
    "--encoder-n-layers", "1",
    "--fusion-n-layers", "1",
    "--encoder-dropout", "0.5",
    "--fusion-dropout", "0.5",
    "--weight-decay", "1e-3",
    "--patience", "10",
]

CONDITIONS = [
    ("wsi_only", ["--strict-baseline", "--wsi-only"]),
    ("tma_only", ["--strict-baseline", "--clinical-only", "--tma-only"]),
    ("wsi_tma",  ["--strict-baseline", "--tma-only"]),
]

# Split of the 323 patients with both slide types (all have tissue-microarray data).
MATCHED_SPLIT = both_slides_split_file()


def matched_split_info() -> dict:
    """Counts of the split file of the 323 patients with both slide types."""
    filtered = json.loads(MATCHED_SPLIT.read_text())
    n_train = sum(1 for r in filtered if r["dataset"] == "training")
    n_test = sum(1 for r in filtered if r["dataset"] == "test")
    return {"cohort": len(filtered), "filtered": len(filtered),
            "train": n_train, "test": n_test}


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
        + cond_flags + FIXED_CONFIG_FLAGS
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

    info = matched_split_info()
    print(f"Matched pathology cohort: {info['cohort']} unique IDs; "
          f"train={info['train']} test={info['test']} "
          f"(split file {MATCHED_SPLIT.relative_to(ROOT)})")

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
