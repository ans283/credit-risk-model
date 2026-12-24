"""Phase 4 — LightGBM and XGBoost behind one small interface, plus cross-validation."""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from credit_risk.features.matrix import MatrixEncoder

LIBRARIES = ("lightgbm", "xgboost")
N_THREADS = max(1, (os.cpu_count() or 2) - 1)  # leave one free so the PC stays usable
MAX_TREES = 5000


def fit_booster(
    library: str,
    params: dict,
    enc: MatrixEncoder,
    X: np.ndarray,
    y: np.ndarray,
    n_trees: int = MAX_TREES,
    valid: tuple[np.ndarray, np.ndarray] | None = None,
    patience: int = 100,
):
    """Train one model. With `valid`, stop once its AUC has not improved for
    `patience` trees; without it, train exactly `n_trees`."""
    if library == "lightgbm":
        full = {"objective": "binary", "metric": "auc", "verbose": -1, "seed": 42,
                "bagging_freq": 1, "num_threads": N_THREADS, **params}
        train = lgb.Dataset(X, y, categorical_feature=enc.categorical_indices)
        if valid is None:
            return lgb.train(full, train, n_trees)
        return lgb.train(
            full, train, n_trees,
            valid_sets=[lgb.Dataset(valid[0], valid[1], reference=train)],
            callbacks=[lgb.early_stopping(patience, verbose=False)],
        )

    full = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
            "seed": 42, "nthread": N_THREADS, **params}
    kwargs = {"feature_types": enc.xgb_feature_types, "enable_categorical": True}
    train = xgb.QuantileDMatrix(X, y, **kwargs)
    if valid is None:
        return xgb.train(full, train, n_trees)
    dvalid = xgb.QuantileDMatrix(valid[0], valid[1], ref=train, **kwargs)
    return xgb.train(full, train, n_trees, evals=[(dvalid, "valid")],
                     early_stopping_rounds=patience, verbose_eval=False)


def n_trees_used(booster) -> int:
    if isinstance(booster, lgb.Booster):
        return booster.best_iteration if booster.best_iteration > 0 else booster.num_trees()
    best = booster.attr("best_iteration")
    return int(best) + 1 if best is not None else booster.num_boosted_rounds()


def predict_booster(booster, enc: MatrixEncoder, X: np.ndarray) -> np.ndarray:
    n = n_trees_used(booster)
    if isinstance(booster, lgb.Booster):
        return booster.predict(X, num_iteration=n)
    data = xgb.DMatrix(X, feature_types=enc.xgb_feature_types, enable_categorical=True)
    return booster.predict(data, iteration_range=(0, n))


def cross_validate(
    library: str,
    params: dict,
    enc: MatrixEncoder,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int,
    patience: int,
    seed: int = 42,
    on_fold: Callable[[int, float], None] | None = None,
) -> tuple[list[float], int]:
    """Return the AUC of each fold and the mean number of trees.

    `on_fold(fold, mean_auc_so_far)` runs after each fold; Optuna uses it to prune."""
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    aucs, trees = [], []
    for i, (tr, va) in enumerate(folds.split(X, y)):
        booster = fit_booster(library, params, enc, X[tr], y[tr],
                              valid=(X[va], y[va]), patience=patience)
        aucs.append(float(roc_auc_score(y[va], predict_booster(booster, enc, X[va]))))
        trees.append(n_trees_used(booster))
        if on_fold:
            on_fold(i, float(np.mean(aucs)))
    return aucs, int(np.mean(trees))


@dataclass
class GBMModel:
    """Trained booster plus the encoder it needs. Works on the raw feature table."""
    library: str
    encoder: MatrixEncoder
    booster: object

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return predict_booster(self.booster, self.encoder, self.encoder.transform(X))
