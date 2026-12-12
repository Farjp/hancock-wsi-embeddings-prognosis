"""Patient characteristics by slide group and median follow-up.

Paper: Table S8; Note S15 (median follow-up).
Output: results/patients_table/patients_table.json
"""
from hancock_prognosis.supplement import patients_table

if __name__ == "__main__":
    patients_table.main()
