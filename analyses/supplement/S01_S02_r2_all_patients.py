"""Tables S1 and S2 in all patients with each slide type (cancer-specific survival).

Run S01_permutation_tests.py, S02_r2_by_fold.py and 04_wsi_comparisons.py first.
Paper: Notes S1 and S2, Tables S1 and S2.
Output: results/r2_all_patients/r2_all_patients.json
"""
from hancock_prognosis.supplement import r2_all_patients

if __name__ == "__main__":
    raise SystemExit(r2_all_patients.main())
