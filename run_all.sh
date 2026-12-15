#!/usr/bin/env bash
# Runs every analysis of the main text and the supplement, in an order in which each script
# finds the outputs it reads. The deep models of Supplementary Notes S4 to S6 are not run
# (see README.md). Usage: bash run_all.sh   (or PYTHON=/path/to/python bash run_all.sh)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"

scripts=(
  analyses/main/01_clinpath_vs_staging.py
  analyses/main/02_clinpath_model_ci.py
  analyses/main/03_clinpath_model_recurrence.py
  analyses/main/04_wsi_comparisons.py
  analyses/main/05_paired_bootstrap.py
  analyses/main/06_power.py
  analyses/supplement/S12_first_analysis.py
  analyses/supplement/S12_design_comparison.py
  analyses/supplement/S12_clinpath_pca.py
  analyses/main/07_descriptive_counts.py
  analyses/main/08_figure1.py
  analyses/supplement/S01_permutation_tests.py
  analyses/supplement/S02_r2_by_fold.py
  analyses/supplement/S01_S02_r2_all_patients.py
  analyses/supplement/S03_competing_risks.py
  analyses/supplement/S03_proportional_hazards.py
  analyses/supplement/S07_model_inputs.py
  analyses/supplement/S10_lymph_node_ratio.py
  analyses/supplement/S10_nodal_category_ph.py
  analyses/supplement/S10_recurrence_calibration.py
  analyses/supplement/S11_hpv_counts.py
  analyses/supplement/S15_pca_variance.py
  analyses/supplement/S15_tiles.py
  analyses/supplement/S15_time_origin.py
  analyses/supplement/S17_recurrence_ten_patients.py
  analyses/supplement/S18_clinical_vs_pathology.py
  analyses/supplement/table_S8_patients.py
  analyses/supplement/S08_monte_carlo_error.py
)

total_start=$SECONDS
for script in "${scripts[@]}"; do
  echo "=== $script"
  start=$SECONDS
  "$PYTHON" "$script"
  echo "=== $script: $((SECONDS - start)) s"
done
echo "=== all ${#scripts[@]} scripts: $(( (SECONDS - total_start) / 60 )) min"
