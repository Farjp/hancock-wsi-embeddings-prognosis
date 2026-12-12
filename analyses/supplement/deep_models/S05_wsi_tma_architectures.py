"""WSI and tissue-microarray deep models with four fusion architectures (323 patients).

Trains the WSI-only, tissue-microarray-only and intermediate fusion models, then the
early (raw concatenation) and deep-joint fusion models, then averages the survival curves
of the WSI-only and tissue-microarray-only models (late fusion). Seeds 42, 7 and 123.
Optional arguments: names of the conditions to train (wsi_only, tma_only, wsi_tma,
wsi_tma_early, wsi_tma_joint); the default is all.

Paper: Note S5 (test concordance index of the WSI-only model varies by +/-0.024 across seeds, the early
fusion model by +/-0.136).
Output: results/deep_models/wsi_tma_architectures/sweep.tsv and one folder per condition and seed
"""
from hancock_prognosis.deep import (pathology_fusion_variants,
                                    pathology_late_fusion, pathology_sweep)

if __name__ == "__main__":
    pathology_sweep.main()
    pathology_fusion_variants.main()
    pathology_late_fusion.main()
