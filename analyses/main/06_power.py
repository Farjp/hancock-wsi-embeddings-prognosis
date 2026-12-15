"""Statistical power and minimum detectable effect for paired concordance-index comparisons.

Paper: Methods 2.5, "Statistical Power"; Supplementary Note S9; the false-positive
bound of the decision rule (at most 3.75%; Methods 2.4 and Note S8); the events needed
to detect a gain of 0.05 (65; Discussion, "Clinical Use and Next Steps").
Input:  results/clinpath_ci/clinpath_ci.json (from 02_clinpath_model_ci.py)
Output: results/power/power.json
"""
from hancock_prognosis import power

if __name__ == "__main__":
    power.main()
