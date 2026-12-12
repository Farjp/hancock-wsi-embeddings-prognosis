"""Permutation test of the R^2 of the first analysis (cancer-specific survival).

Paper: Note S1, Table S1 (blood rows; the lymph-node and primary-tumor rows come
from S01_S02_r2_all_patients.py).
Run after S12_first_analysis.py, whose observed R^2 it cross-checks.
Output: results/permutation_tests/permutation_tests.json
"""
from hancock_prognosis.supplement import permutation_tests

if __name__ == "__main__":
    permutation_tests.main()
