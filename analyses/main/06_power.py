"""Statistical power and minimum detectable effect for paired concordance-index comparisons.

Paper: Methods, "Statistical Power"; Supplementary Note S9.
Input:  results/clinpath_ci/clinpath_ci.json (from 02_clinpath_model_ci.py)
Output: results/power/power.json
"""
from hancock_prognosis import power

if __name__ == "__main__":
    power.main()
