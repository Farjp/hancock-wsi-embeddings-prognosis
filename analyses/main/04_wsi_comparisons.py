"""WSI comparisons: the Clin+Path model against the model with added
primary-tumor or lymph-node WSI, for cancer-specific survival and recurrence,
in all test patients and by nodal stage.

Paper: Table 1 (rows 1 to 4, with the intervals of 05_paired_bootstrap.py),
Figure 1, Notes S12 and S16, Tables S4 and S5.
Output: results/wsi_comparisons/wsi_comparisons.json
"""
import sys

from hancock_prognosis import wsi_comparisons

if __name__ == "__main__":
    sys.exit(wsi_comparisons.main())
