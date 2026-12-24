"""Phase 4 — Compact numeric matrix for the gradient boosting models.

Everything becomes float32, with categories stored as integer codes learned on the
training split. Missing and unseen values stay NaN, which LightGBM and XGBoost
handle natively. This keeps memory low enough for an 8 GB laptop.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MatrixEncoder:
    features: list[str]
    categories: dict[str, list[str]]

    @classmethod
    def fit(cls, X: pd.DataFrame, exclude: list[str]) -> MatrixEncoder:
        features = [c for c in X.columns if c not in exclude]
        categories = {
            c: sorted(X[c].dropna().astype(str).unique())
            for c in features
            if not pd.api.types.is_numeric_dtype(X[c])
        }
        return cls(features, categories)

    @property
    def categorical_indices(self) -> list[int]:
        return [i for i, c in enumerate(self.features) if c in self.categories]

    @property
    def xgb_feature_types(self) -> list[str]:
        return ["c" if c in self.categories else "q" for c in self.features]

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), len(self.features)), dtype=np.float32)
        for i, col in enumerate(self.features):
            if col in self.categories:
                codes = {v: k for k, v in enumerate(self.categories[col])}
                values = X[col].astype(object)
                out[:, i] = values.where(values.isna(), values.astype(str)).map(codes)
            else:
                out[:, i] = X[col].to_numpy(dtype=np.float32, na_value=np.nan)
        return out
