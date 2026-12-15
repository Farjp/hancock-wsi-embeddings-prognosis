"""Hyperparameter search for the deep clinical-only model, cancer-specific survival.

Tests whether tuning the deep network (without WSI) closes its gap to the linear
Clin+Path model. A 40-trial Bayesian search (Optuna, tree-structured Parzen
estimator) over architecture, dropout, learning rate and regularization is
run on seed 42, scored by the validation concordance index at the epoch of
lowest validation loss. The best settings are then trained on seeds 42, 7 and
123 and compared in the test patients with the fixed configuration.

The test concordance indices of the fixed configuration for seeds 42, 7 and
123 (FIXED_CONFIG_TEST_CINDEX below) come from earlier training runs on the CPU;
no script in this repository trains them (see clinical_only_ten_seeds.py).
The paper's retuned runs, and its run of step 0 (the fixed configuration, seed
42), were trained on the GPU. Note S4's change in the test concordance index
(-0.001) therefore compares GPU runs with CPU runs. With the GPU runs of the
fixed configuration for seeds 42 (0.7255, step 0; printed, not stored) and 7
(0.7275, clinical_only_ten_seeds.py) in place of the CPU values for those seeds,
it is +0.0005.

Paper: Note S4 (best validation c 0.788 against 0.791 for the fixed
configuration; change in the test concordance index of -0.001).
Output: results/deep_models/retuning/retuning_results.json
"""

from __future__ import annotations

import json
import subprocess
import sys
import numpy as np
import optuna
from pathlib import Path
import warnings

from hancock_prognosis.paths import REPO_ROOT, results_dir

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

ROOT = REPO_ROOT
PYTHON = sys.executable
TRAIN_MODULE = "hancock_prognosis.deep.train_run"
EVAL_MODULE = "hancock_prognosis.deep.evaluate_run"
CONFIG = "configs/css.json"  # relative to the repository root

OUTPUT_DIR = results_dir("deep_models/retuning")

# ── Fixed configuration of the deep clinical-only model ─
FIXED_CONFIG = {
    "encoder_hidden_dim": 64,
    "encoder_output_dim": 32,
    "encoder_n_layers": 1,
    "encoder_dropout": 0.5,
    "fusion_n_layers": 1,
    "fusion_dropout": 0.5,
    "lr": 3e-4,
    "weight_decay": 1e-3,
    "patience": 10,
}

# Test c-indices of the fixed configuration for seeds 42, 7 and 123, from earlier
# training runs of the same configuration on the CPU, not trained by this code
# (see clinical_only_ten_seeds.py).
FIXED_CONFIG_TEST_CINDEX = {42: 0.7283, 7: 0.7299, 123: 0.7134}
FIXED_CONFIG_MEAN = float(np.mean(list(FIXED_CONFIG_TEST_CINDEX.values())))
FIXED_CONFIG_STD = float(np.std(list(FIXED_CONFIG_TEST_CINDEX.values())))

EVAL_SEEDS = [42, 7, 123]
OPTUNA_SEED = 42
N_TRIALS = 40
TUNING_SEED = 42  # seed used during HP search (val split deterministic)

SEARCH_SPACE = {
    "encoder_hidden_dim": [32, 64, 128],
    "encoder_output_dim": [16, 32, 64],
    "encoder_n_layers": [1, 2, 3],
    "encoder_dropout": [0.1, 0.3, 0.5, 0.7],
    "fusion_n_layers": [1, 2, 3],
    "fusion_dropout": [0.1, 0.3, 0.5, 0.7],
    "lr": [1e-4, 3e-4, 1e-3],
    "weight_decay": [1e-5, 1e-4, 1e-3],
    "patience": [10, 20],
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_flags(params: dict, seed: int) -> list[str]:
    return [
        "--no-tma", "--clinical-only", "--strict-baseline",
        "--encoder-hidden-dim", str(params["encoder_hidden_dim"]),
        "--encoder-output-dim", str(params["encoder_output_dim"]),
        "--encoder-n-layers", str(params["encoder_n_layers"]),
        "--encoder-dropout", str(params["encoder_dropout"]),
        "--fusion-n-layers", str(params["fusion_n_layers"]),
        "--fusion-dropout", str(params["fusion_dropout"]),
        "--lr", str(params["lr"]),
        "--weight-decay", str(params["weight_decay"]),
        "--patience", str(params["patience"]),
        "--seed", str(seed),
    ]


def run_training(params: dict, seed: int, out_dir: Path) -> dict:
    """Train one model, return dict with val and test c-indices (NaN on failure)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [PYTHON, "-m", TRAIN_MODULE, "--config", CONFIG, "--output-dir", str(out_dir)] + build_flags(params, seed)

    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    if res.returncode != 0:
        print(f"  [WARN] training failed (seed={seed}): {res.stderr[-500:]}", file=sys.stderr)
        return {"val_c_index": float("nan"), "test_c_index": float("nan")}

    # Parse val c_index at best_epoch (argmin val_loss — early-stopping criterion)
    hist_file = out_dir / "training_history.json"
    val_c = float("nan")
    if hist_file.exists():
        history = json.loads(hist_file.read_text())
        vl = history.get("val_loss", [])
        vc = history.get("val_c_index", [])
        if vl and vc:
            best_ep = int(np.argmin(vl))
            val_c = float(vc[best_ep]) if best_ep < len(vc) else float("nan")

    # Evaluate on test set
    cmd_eval = [PYTHON, "-m", EVAL_MODULE, "--output-dir", str(out_dir)]
    res_eval = subprocess.run(cmd_eval, capture_output=True, text=True, cwd=str(ROOT))
    test_c = float("nan")
    metrics_file = out_dir / "test_metrics.json"
    if res_eval.returncode == 0 and metrics_file.exists():
        test_c = float(json.loads(metrics_file.read_text()).get("c_index", float("nan")))

    return {"val_c_index": val_c, "test_c_index": test_c}


# ── Optuna objective ──────────────────────────────────────────────────────────

def make_objective(trials_log: list[dict]):
    def objective(trial: optuna.Trial) -> float:
        params = {
            "encoder_hidden_dim": trial.suggest_categorical("encoder_hidden_dim", SEARCH_SPACE["encoder_hidden_dim"]),
            "encoder_output_dim": trial.suggest_categorical("encoder_output_dim", SEARCH_SPACE["encoder_output_dim"]),
            "encoder_n_layers": trial.suggest_int("encoder_n_layers", 1, 3),
            "encoder_dropout": trial.suggest_categorical("encoder_dropout", SEARCH_SPACE["encoder_dropout"]),
            "fusion_n_layers": trial.suggest_int("fusion_n_layers", 1, 3),
            "fusion_dropout": trial.suggest_categorical("fusion_dropout", SEARCH_SPACE["fusion_dropout"]),
            "lr": trial.suggest_categorical("lr", [float(x) for x in SEARCH_SPACE["lr"]]),
            "weight_decay": trial.suggest_categorical("weight_decay", [float(x) for x in SEARCH_SPACE["weight_decay"]]),
            "patience": trial.suggest_categorical("patience", SEARCH_SPACE["patience"]),
        }

        trial_dir = OUTPUT_DIR / "optuna_trials" / f"trial_{trial.number:04d}"
        result = run_training(params, TUNING_SEED, trial_dir)
        val_c = result["val_c_index"]

        trials_log.append({
            "trial": trial.number,
            "params": params,
            "val_c_index": val_c,
        })

        completed = sum(1 for t in trials_log if not np.isnan(t["val_c_index"]))
        best_so_far = max((t["val_c_index"] for t in trials_log if not np.isnan(t["val_c_index"])), default=float("nan"))
        print(f"  Trial {trial.number:3d}/{N_TRIALS}  val_c={val_c:.4f}  best={best_so_far:.4f}", flush=True)

        return val_c if not np.isnan(val_c) else 0.0

    return objective


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("Hyperparameter search for the deep clinical-only model")
    print("=" * 60)
    print(f"  N trials     : {N_TRIALS}")
    print(f"  Sampler      : Optuna TPE (seed={OPTUNA_SEED})")
    print(f"  Tuning seed  : {TUNING_SEED}")
    print(f"  Eval seeds   : {EVAL_SEEDS}")
    print(f"  Fixed configuration : {FIXED_CONFIG_MEAN:.4f} ± {FIXED_CONFIG_STD:.4f}")
    print()

    # ── Step 0: validation c_index of the fixed configuration ─────────────────
    print("Step 0: Running the fixed configuration (seed=42) to get its validation c_index...")
    baseline_dir = OUTPUT_DIR / "fixed_configuration_seed42"
    baseline_result = run_training(FIXED_CONFIG, TUNING_SEED, baseline_dir)
    fixed_val_c = baseline_result["val_c_index"]
    print(f"  Fixed configuration val_c={fixed_val_c:.4f}  test_c={baseline_result['test_c_index']:.4f}")

    # ── Step 1: Optuna search ─────────────────────────────────────────────────
    print(f"\nStep 1: Running {N_TRIALS} Optuna trials...")
    trials_log: list[dict] = []
    sampler = optuna.samplers.TPESampler(seed=OPTUNA_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler,
                                 study_name="retuning_clinical_only")
    study.optimize(make_objective(trials_log), n_trials=N_TRIALS)

    best_params = study.best_params
    best_val_c = study.best_value
    print(f"\n  Best val c_index: {best_val_c:.4f}")
    print(f"  Best params: {best_params}")

    # ── Step 2: Evaluate best params on 3 seeds ───────────────────────────────
    print(f"\nStep 2: Evaluating best params on seeds {EVAL_SEEDS}...")
    retuned_results: dict[int, dict] = {}
    for seed in EVAL_SEEDS:
        print(f"  Seed {seed}...")
        out_dir = OUTPUT_DIR / f"retuned_seed_{seed}"
        r = run_training(best_params, seed, out_dir)
        retuned_results[seed] = r
        print(f"    val_c={r['val_c_index']:.4f}  test_c={r['test_c_index']:.4f}")

    retuned_test_vals = [v["test_c_index"] for v in retuned_results.values()
                         if not np.isnan(v["test_c_index"])]
    retuned_mean = float(np.mean(retuned_test_vals)) if retuned_test_vals else float("nan")
    retuned_std = float(np.std(retuned_test_vals)) if len(retuned_test_vals) > 1 else float("nan")
    delta_mean = retuned_mean - FIXED_CONFIG_MEAN

    print(f"\n  Fixed    : {FIXED_CONFIG_MEAN:.4f} ± {FIXED_CONFIG_STD:.4f}")
    print(f"  Retuned  : {retuned_mean:.4f} ± {retuned_std:.4f}")
    print(f"  Δc       : {delta_mean:+.4f}")

    # ── Step 3: Save structured JSON ─────────────────────────────────────────
    result = {
        "experiment": "retuning_experiment",
        "date": "2026-05-20",
        "modality": "clinical_only",
        "description": "Bounded Optuna TPE retuning of the fixed-configuration clinical-only deep model",
        "fixed_recipe": FIXED_CONFIG,
        "search_space": SEARCH_SPACE,
        "compute_budget": {
            "n_trials": N_TRIALS,
            "sampler": "TPE",
            "optuna_seed": OPTUNA_SEED,
            "tuning_seed": TUNING_SEED,
            "stopping_criteria": "fixed_budget",
        },
        "baseline_val_c_index": fixed_val_c,
        "best_params": best_params,
        "best_val_c_index": best_val_c,
        "baseline": {
            "per_seed": {str(s): FIXED_CONFIG_TEST_CINDEX[s] for s in EVAL_SEEDS},
            "mean_c_index": FIXED_CONFIG_MEAN,
            "std_c_index": FIXED_CONFIG_STD,
            "source": "clinical_only_ten_seeds (seeds 42, 7, 123, earlier runs)",
        },
        "retuned": {
            "per_seed": {str(s): retuned_results[s] for s in EVAL_SEEDS},
            "mean_c_index": retuned_mean,
            "std_c_index": retuned_std,
        },
        "delta_c_index": delta_mean,
        "trials": trials_log,
    }

    json_path = OUTPUT_DIR / "retuning_results.json"
    json_path.write_text(json.dumps(result, indent=2))
    print(f"\nSaved JSON: {json_path}")

    print(f"\n{'=' * 60}")
    print("FINAL FILE PATHS")
    print(f"{'=' * 60}")
    print(f"JSON:                {json_path}")


if __name__ == "__main__":
    main()
