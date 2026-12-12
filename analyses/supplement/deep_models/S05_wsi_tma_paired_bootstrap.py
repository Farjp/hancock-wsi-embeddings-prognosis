"""Paired bootstrap of the change in concordance index from adding tissue-microarray inputs to WSI.

Needs the checkpoints written by S05_wsi_tma_architectures.py.

Paper: Notes S5 and S13 (mean Delta c between -0.017 and +0.029 over three seeds; every
seed's 95% interval includes zero; 69 test patients, 13 events).
Output: results/deep_models/wsi_tma_bootstrap/bootstrap_summary.json
"""
from hancock_prognosis.deep import fusion_bootstrap

if __name__ == "__main__":
    fusion_bootstrap.main()
