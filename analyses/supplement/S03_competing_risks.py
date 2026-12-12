"""Fine-Gray and cause-specific Cox models, and Aalen-Johansen cumulative
incidence (cancer-specific survival).

Paper: Note S3.
Output: results/competing_risks/*.json
"""
from hancock_prognosis.supplement import competing_risks

if __name__ == "__main__":
    competing_risks.main()
