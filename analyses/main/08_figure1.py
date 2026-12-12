"""Figure 1: change in concordance index per seed, in five comparisons.

Paper: Figure 1.
Run after 05_paired_bootstrap.py.
Output: figures/figure1_delta_c_per_seed.pdf and .png
"""
from hancock_prognosis import figure1

if __name__ == "__main__":
    figure1.main()
