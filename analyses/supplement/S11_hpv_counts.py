"""Tumor site and HPV/p16 status of the patients, with the events among them.

Paper: Note S11.
Output: results/hpv_counts/hpv_counts.txt
"""
from hancock_prognosis.supplement import hpv_counts

if __name__ == "__main__":
    hpv_counts.main()
