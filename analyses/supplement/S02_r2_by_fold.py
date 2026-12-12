"""R^2 of the first analysis in training, validation and test patients
(cancer-specific survival).

Paper: Note S2, Table S2 (blood rows; the lymph-node and primary-tumor rows come
from S01_S02_r2_all_patients.py).
Run after S01_permutation_tests.py, whose test R^2 it cross-checks.
Output: results/r2_by_fold/r2_by_fold.json
"""
from hancock_prognosis.supplement import r2_by_fold

if __name__ == "__main__":
    r2_by_fold.main()
