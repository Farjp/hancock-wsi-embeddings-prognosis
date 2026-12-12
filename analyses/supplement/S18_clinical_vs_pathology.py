"""Models with the clinical variables alone and with the pathology-report fields
alone, for cancer-specific survival (post hoc).

Paper: Note S18; Discussion.
Run after S07_model_inputs.py and 05_paired_bootstrap.py.
Output: results/clinical_vs_pathology/clinical_vs_pathology.json
"""
import sys

from hancock_prognosis.supplement import clinical_vs_pathology

if __name__ == "__main__":
    sys.exit(clinical_vs_pathology.main())
