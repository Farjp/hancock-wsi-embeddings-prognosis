"""Clin+Path model for recurrence: concordance index and bootstrap confidence intervals.

Paper: Results, "Clin+Path Model Performance"; Supplementary Note S9.
Output: results/clinpath_recurrence/clinpath_recurrence.json
"""
from hancock_prognosis import clinpath_recurrence

if __name__ == "__main__":
    clinpath_recurrence.main()
