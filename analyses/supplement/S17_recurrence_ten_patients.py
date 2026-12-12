"""Recurrence analyses with the 10 patients whose first recurrence, metastasis or
progression is recorded before their first treatment.

Paper: Note S17.
Run after 03_clinpath_model_recurrence.py and 04_wsi_comparisons.py.
Output: results/recurrence_ten_patients/recurrence_ten_patients.json
"""
import sys

from hancock_prognosis.supplement import recurrence_ten_patients

if __name__ == "__main__":
    sys.exit(recurrence_ten_patients.main())
