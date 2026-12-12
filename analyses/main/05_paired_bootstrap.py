"""Paired bootstrap intervals with 10,000 resamples: the four WSI comparisons in
all test patients and by nodal stage, and the Clin+Path model against the
staging-only model.

Paper: Table 1 (95% CIs), Figure 1, Notes S8 and S16, Tables S4 and S5.
Run after 01_clinpath_vs_staging.py and 04_wsi_comparisons.py.
Output: results/paired_bootstrap/paired_bootstrap.json
"""
import sys

from hancock_prognosis import paired_bootstrap

if __name__ == "__main__":
    sys.exit(paired_bootstrap.main())
