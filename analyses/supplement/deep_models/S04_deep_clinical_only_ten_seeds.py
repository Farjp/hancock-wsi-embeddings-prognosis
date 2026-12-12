"""Deep clinical-only model over ten training runs (cancer-specific survival).

Trains seeds 4 to 10 and combines them with earlier runs for seeds 42, 7 and 123.

Paper: Note S4 (deep clinical-only c = 0.720 +/- 0.010 over ten runs and nine distinct seeds).
Output: results/deep_models/clinical_only_ten_seeds/ten_seed_summary.json
"""
from hancock_prognosis.deep import clinical_only_ten_seeds

if __name__ == "__main__":
    clinical_only_ten_seeds.main()
