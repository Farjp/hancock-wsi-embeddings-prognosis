"""Bounds that keep their 500 resamples and lie within two Monte Carlo errors of
their threshold.

Paper: Note S8 (the paragraph on resamples).
Run last: it reads the outputs of S12_design_comparison.py,
S17_recurrence_ten_patients.py, S10_lymph_node_ratio.py and
04_wsi_comparisons.py, and the stored deep-model intervals.
Output: results/monte_carlo_error/monte_carlo_error.json
"""
import sys

from hancock_prognosis.supplement import monte_carlo_error

if __name__ == "__main__":
    sys.exit(monte_carlo_error.main())
