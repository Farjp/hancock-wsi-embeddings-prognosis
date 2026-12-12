"""Deep model with gated attention-based pooling of the WSI slide embeddings (cancer-specific survival).

Two runs on the default split (seed 42; 520 training, 91 validation and 152 test
patients), each trained and then scored in the test patients:

  attention_pooling  Clin+Path variables (25 variables), four tissue-microarray
                     cell densities (CD3 and CD8, tumor center and invasion
                     front), and the lymph-node and primary-tumor slides. Each
                     slide enters as 256 randomly drawn patch embeddings pooled by
                     gated attention instead of the mean over all patches. Patients
                     without a slide stay in the data and their missing input is
                     masked (masked fusion). Scored in the 152 test patients, of
                     whom 150 have at least one slide.
  clinical_only      the same Clin+Path variables and cell densities without any
                     WSI input. Scored in all 152 test patients.

Both networks use an earlier configuration than the deep clinical-only model of
Note S4 (hidden width 128, latent size 64, two encoder layers, dropout 0.5, weight
decay 1e-4, patience 20). The commands below are rebuilt from the saved
configuration of each original run; every other setting is the default of
hancock_prognosis.config.ModelConfig. Optional argument --device (default auto).

Paper: Note S6 (concordance index 0.640 with attention pooling, 0.701 without WSI input).
Output: results/deep_models/attention_pooling/<run>/test_metrics.json and the run's
configuration, training history and logs.
"""
import argparse
import json
import subprocess
import sys

from hancock_prognosis.paths import REPO_ROOT, results_dir

CONFIG = "configs/css.json"  # relative to the repository root

# Flags that differ from the defaults of ModelConfig, per run.
RUNS = {
    "attention_pooling": [
        "--strict-baseline",
        "--complete-case", "false",
        "--fusion-type", "masked",
        "--wsi-aggregation", "attention_mil",
    ],
    "clinical_only": [
        "--strict-baseline",
        "--clinical-only",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    out_base = results_dir("deep_models/attention_pooling")
    for name, flags in RUNS.items():
        out_dir = out_base / name
        train = [sys.executable, "-m", "hancock_prognosis.deep.train_run",
                 "--config", CONFIG, "--output-dir", str(out_dir),
                 "--device", args.device] + flags
        evaluate = [sys.executable, "-m", "hancock_prognosis.deep.evaluate_run",
                    "--output-dir", str(out_dir), "--device", args.device]
        print(f"=== {name} ===\n  {' '.join(train)}", flush=True)
        subprocess.run(train, check=True, cwd=REPO_ROOT)
        subprocess.run(evaluate, check=True, cwd=REPO_ROOT)
        metrics = json.loads((out_dir / "test_metrics.json").read_text())
        print(f"  {name}: concordance index {metrics['c_index']:.4f}", flush=True)


if __name__ == "__main__":
    main()
