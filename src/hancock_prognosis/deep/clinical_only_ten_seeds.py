"""Deep clinical-only model over ten training runs, cancer-specific survival.

Trains the fixed-configuration deep network on the Clin+Path variables alone
(no WSI, no tissue-microarray densities) with seeds 4 to 10 and combines the
test concordance indices with those of earlier runs of the same configuration for
seeds 42, 7 and 123 (listed in EXISTING below; not rerun here). The ten runs
span nine distinct seeds, because seed 7 appears twice. The mean and standard
deviation show how far the deep network falls short of the linear Clin+Path model.

Paper: Note S4 (c = 0.720 +/- 0.010, mean +/- standard deviation).
Output: results/deep_models/clinical_only_ten_seeds/ten_seed_summary.json
"""
import sys
import os
import json
import subprocess
import numpy as np
from pathlib import Path
from datetime import datetime

from hancock_prognosis.paths import REPO_ROOT, results_dir

ROOT = REPO_ROOT
PYTHON = sys.executable
TRAIN_MODULE = "hancock_prognosis.deep.train_run"
EVAL_MODULE = "hancock_prognosis.deep.evaluate_run"
CONFIG = "configs/css.json"  # relative to the repository root
OUTPUT_BASE = results_dir("deep_models/clinical_only_ten_seeds")

# ── existing seeds 1-3: earlier training runs of the same configuration ───────
EXISTING = [
    {"seed_label": 1, "seed": 42, "c_index": 0.7283, "source": "existing"},
    {"seed_label": 2, "seed": 7,  "c_index": 0.7299, "source": "existing"},
    {"seed_label": 3, "seed": 123,"c_index": 0.7134, "source": "existing"},
]

# ── new seeds 4-10 ────────────────────────────────────────────────────────────
# skip a seed if its metrics file exists
NEW_SEEDS = [4, 5, 6, 7, 8, 9, 10]

FIXED_CONFIG_FLAGS = [
    "--no-tma", "--clinical-only", "--strict-baseline",
    "--encoder-hidden-dim", "64",
    "--encoder-output-dim", "32",
    "--encoder-n-layers", "1",
    "--encoder-dropout", "0.5",
    "--fusion-n-layers", "1",
    "--fusion-dropout", "0.5",
    "--weight-decay", "1e-3",
    "--patience", "10",
]


def run_seed(seed: int, seed_label: int) -> dict:
    out_dir = OUTPUT_BASE / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd_train = [
        PYTHON, "-m", TRAIN_MODULE,
        "--config", CONFIG,
        "--output-dir", str(out_dir),
        "--seed", str(seed),
    ] + FIXED_CONFIG_FLAGS

    result = subprocess.run(cmd_train, capture_output=True, text=True, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"  [ERROR] seed={seed} training failed:", file=sys.stderr)
        print(result.stderr[-2000:], file=sys.stderr)
        return None

    cmd_eval = [PYTHON, "-m", EVAL_MODULE, "--output-dir", str(out_dir)]
    result_eval = subprocess.run(cmd_eval, capture_output=True, text=True, cwd=str(ROOT))
    if result_eval.returncode != 0:
        print(f"  [ERROR] seed={seed} evaluation failed:", file=sys.stderr)
        print(result_eval.stderr[-2000:], file=sys.stderr)
        return None

    metrics_file = out_dir / "test_metrics.json"
    if not metrics_file.exists():
        print(f"  [ERROR] metrics file missing for seed={seed}", file=sys.stderr)
        return None

    with open(metrics_file) as f:
        m = json.load(f)

    c = m.get("concordance_index", m.get("c_index", float("nan")))
    print(f"Seed {seed_label} complete: c={c:.4f}", flush=True)
    return {"seed_label": seed_label, "seed": seed, "c_index": c, "source": "new"}


def main() -> None:
    # ── run new seeds ─────────────────────────────────────────────────────────
    print("=" * 60)
    print("Deep clinical-only model — running seeds 4-10")
    print("=" * 60)

    new_results = []
    for label, seed in enumerate(NEW_SEEDS, start=4):
        # skip if already evaluated
        metrics_path = OUTPUT_BASE / f"seed_{seed}/test_metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                m = json.load(f)
            c = m.get("concordance_index", m.get("c_index", float("nan")))
            print(f"\n--- Seed {label} (random_seed={seed}) --- [cached]", flush=True)
            print(f"Seed {label} complete: c={c:.4f} (cached)", flush=True)
            new_results.append({"seed_label": label, "seed": seed, "c_index": c, "source": "new"})
            continue
        print(f"\n--- Seed {label} (random_seed={seed}) ---", flush=True)
        r = run_seed(seed, label)
        if r is not None:
            new_results.append(r)

    all_results = EXISTING + new_results
    c_values = np.array([r["c_index"] for r in all_results])
    mean_c = float(np.mean(c_values))
    std_c  = float(np.std(c_values, ddof=1))
    min_c  = float(np.min(c_values))
    max_c  = float(np.max(c_values))

    prior_std = 0.0091  # standard deviation of the three earlier runs

    # ── save JSON summary ─────────────────────────────────────────────────────
    summary = {
        "experiment": "clinical_only_ten_seeds",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "results": all_results,
        "aggregate": {
            "n_seeds": len(all_results),
            "mean_c": round(mean_c, 4),
            "std_c": round(std_c, 4),
            "min_c": round(min_c, 4),
            "max_c": round(max_c, 4),
        },
        "prior_3seed_std": prior_std,
    }
    with open(OUTPUT_BASE / "ten_seed_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("AGGREGATE RESULTS")
    print("=" * 60)
    print(f"{'Seed':>6} {'Random Seed':>12} {'C-index':>10}  Source")
    print("-" * 46)
    for r in all_results:
        print(f"{r['seed_label']:>6} {r['seed']:>12} {r['c_index']:>10.4f}  {r['source']}")
    print("-" * 46)
    print(f"{'Mean':>6} {'':>12} {mean_c:>10.4f}")
    print(f"{'Std':>6} {'':>12} {std_c:>10.4f}")
    print(f"{'Min':>6} {'':>12} {min_c:>10.4f}")
    print(f"{'Max':>6} {'':>12} {max_c:>10.4f}")

    # ── std tightened? ────────────────────────────────────────────────────────
    tightened = "YES" if std_c < prior_std else "NO"
    print(f"\nStandard deviation comparison:")
    print(f"  3-seed std (prior): ±{prior_std:.4f}")
    print(f"  10-seed std (new):  ±{std_c:.4f}")
    print(f"  Smaller with ten runs? {tightened}")

    # ── summary sentence ──────────────────────────────────────────────────────
    paper_line = (
        f"Deep clinical-only model, 10 seeds: mean c={mean_c:.4f} ± {std_c:.4f} "
        f"(range {min_c:.4f}–{max_c:.4f}), full cohort n=763."
    )
    print(f"\nSummary sentence:")
    print(f"  \"{paper_line}\"")


if __name__ == "__main__":
    main()
