"""Share of the variance of the WSI embeddings kept by their 16 principal components.

Paper: Note S15, "Feature encoding".
Output: results/pca_variance/pca_variance.json
"""
from hancock_prognosis.supplement import pca_variance

if __name__ == "__main__":
    pca_variance.main()
