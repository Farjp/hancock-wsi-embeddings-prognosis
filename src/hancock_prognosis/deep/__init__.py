"""Deep neural-network survival models of Supplementary Notes S4, S5 and S6.

The models are discrete-time neural survival models: one multilayer-perceptron
encoder per input (Clin+Path variables, lymph-node WSI embeddings, primary-tumor
WSI embeddings, tissue-microarray cell densities), a fusion step and a hazard
head. The paper compares them with the linear Clin+Path model; the main
analyses do not use them.

  models/    encoders, fusion strategies, hazard head and the full network
  training/  loss, training loop with early stopping, test-set evaluation
  utils/     seeds and device, logging, JSON input and output
  dataset.py, feature_alignment.py   tensors and patient selection
  train_run.py, evaluate_run.py      train one model, then score it
"""
