"""Counts and checks that the paper prints and no other module computes.

Paper: Methods 2.1 ("Cohort and Endpoints"), Notes S7, S9, S12 and S15 (the module's
docstring lists each number).
Run after 02_clinpath_model_ci.py, 03_clinpath_model_recurrence.py,
04_wsi_comparisons.py and S12_design_comparison.py, whose outputs it reads.
Output: results/descriptive_counts/descriptive_counts.json
"""
import sys

from hancock_prognosis import descriptive_counts

if __name__ == "__main__":
    sys.exit(descriptive_counts.main())
