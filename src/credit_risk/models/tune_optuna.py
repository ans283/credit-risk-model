"""Phase 4 — Optuna hyperparameter search (TPE sampler + MedianPruner).

TODO:
- Objective = mean CV AUC
- Search: num_leaves, learning_rate, min_child_samples, reg_alpha, reg_lambda,
  colsample_bytree, subsample
- Log each trial to MLflow
"""
