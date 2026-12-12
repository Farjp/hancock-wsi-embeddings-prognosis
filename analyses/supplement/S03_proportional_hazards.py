"""Test of proportional hazards for the Cox models of cancer-specific survival.

Paper: Note S3, last paragraph.
Output: results/proportional_hazards/ph_results.json
"""
from hancock_prognosis.supplement import proportional_hazards

if __name__ == "__main__":
    proportional_hazards.main()
