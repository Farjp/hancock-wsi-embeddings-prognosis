"""First analysis of added prognostic value (cancer-specific survival), the
standalone models and the tumor-site subgroups.

Paper: Notes S8, S11, S12, S13 and S16; Table S4, first analysis.
Output: results/complementarity/complementarity.json
"""
from hancock_prognosis import complementarity

if __name__ == "__main__":
    complementarity.main()
