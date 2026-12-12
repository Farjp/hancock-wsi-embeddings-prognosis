"""Clin+Path model versus the staging-only model (cancer-specific survival).

Paper: Results, "Clin+Path Model Performance" and "Staging-Only Model"; Table 1, last row.
Output: results/clinpath_vs_staging/clinpath_vs_staging.json
"""
from hancock_prognosis import clinpath_vs_staging

if __name__ == "__main__":
    clinpath_vs_staging.main()
