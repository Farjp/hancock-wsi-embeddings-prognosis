"""Hyperparameter search for the deep clinical-only model (cancer-specific survival).

A 40-trial Bayesian search over architecture, dropout, learning rate and
regularization, then the best settings on seeds 42, 7 and 123. With the fixed
configuration on seed 42, the script trains 44 models.

Paper: Note S4 (best validation c 0.788 against 0.791 for the fixed configuration;
change in the test concordance index of -0.001).
Output: results/deep_models/retuning/retuning_results.json
"""
from hancock_prognosis.deep import retuning

if __name__ == "__main__":
    retuning.main()
