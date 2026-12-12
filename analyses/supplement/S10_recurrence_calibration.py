"""Integrated Brier score and median follow-up of the Clin+Path model for recurrence.

Paper: Supplementary Note S10 (integrated Brier score) and Note S15 (median follow-up).
Output: results/recurrence_calibration/recurrence_calibration.json
"""
from hancock_prognosis.supplement import recurrence_calibration

if __name__ == "__main__":
    recurrence_calibration.main()
