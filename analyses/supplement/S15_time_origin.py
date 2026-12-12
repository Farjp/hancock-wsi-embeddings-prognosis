"""Cancer-specific survival counted from surgery, and the Clin+Path model without
the days from diagnosis to first treatment.

Paper: Note S15, "Endpoint construction".
Run after 05_paired_bootstrap.py.
Output: results/time_origin/time_origin.json
"""
import sys

from hancock_prognosis.supplement import time_origin

if __name__ == "__main__":
    sys.exit(time_origin.main())
