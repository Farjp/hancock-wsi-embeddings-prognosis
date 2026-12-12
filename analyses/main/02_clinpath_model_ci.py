"""Bootstrap confidence intervals of the Clin+Path model's concordance index (cancer-specific survival).

Paper: Results, "Clin+Path Model Performance"; Supplementary Note S9 (its
bootstrap standard deviations give the standard error used for the minimum detectable effect).
Output: results/clinpath_ci/clinpath_ci.json
"""
from hancock_prognosis import clinpath_ci

if __name__ == "__main__":
    clinpath_ci.main()
