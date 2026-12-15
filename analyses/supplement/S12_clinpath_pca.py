"""The Clin+Path variables compressed to 16 principal components, cancer-specific survival.

Paper: Note S12 (0.751 for 16 components with a penalty of 0.1).
Output: results/clinpath_pca/clinpath_pca.json
"""
from hancock_prognosis.supplement import clinpath_pca

if __name__ == "__main__":
    clinpath_pca.main()
