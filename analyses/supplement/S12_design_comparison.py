"""First analysis and main analysis for blood biomarkers (all 763 patients) and
for lymph-node and primary-tumor WSI in the 323 patients with both slide types
(cancer-specific survival).

Paper: Notes S12, S13 and S16; Table S4 (blood biomarkers).
Output: results/design_comparison/design_comparison.json
"""
from hancock_prognosis.supplement import design_comparison

if __name__ == "__main__":
    design_comparison.main()
