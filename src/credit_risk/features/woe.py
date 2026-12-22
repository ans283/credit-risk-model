"""Phase 3 — WoE binning and feature selection for the scorecard.

WoE of a bin = ln(share of goods in bin / share of bads in bin), so a HIGHER WoE
means a SAFER bin. IV sums this over the bins: < 0.02 is not useful, 0.1-0.3 is
medium, > 0.5 is unusually strong and worth a leakage check.

Everything here must be fitted on the training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from optbinning import BinningProcess


def prepare(X: pd.DataFrame) -> pd.DataFrame:
    """Give optbinning plain float / object columns with NaN for missing."""
    out = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            out[col] = X[col].astype(float)
        else:
            s = X[col].astype(object)
            out[col] = s.where(s.notna(), np.nan)
    return pd.DataFrame(out, index=X.index)


def fit_binning(X: pd.DataFrame, y: pd.Series, n_jobs: int = 4) -> BinningProcess:
    """Optimal binning per feature: at least 5% of rows per bin, monotonic or
    single-peak/valley trend. Missing values get their own bin."""
    X = prepare(X)
    categorical = [c for c in X.columns if X[c].dtype == object]
    process = BinningProcess(
        variable_names=list(X.columns),
        categorical_variables=categorical,
        max_n_bins=8,
        min_bin_size=0.05,
        n_jobs=n_jobs,
    )
    return process.fit(X, y.to_numpy())


def iv_table(process: BinningProcess) -> pd.DataFrame:
    summary = process.summary()[["name", "dtype", "n_bins", "iv"]]
    summary = summary.assign(iv=summary["iv"].astype(float))
    return summary.sort_values("iv", ascending=False).reset_index(drop=True)


def transform_woe(process: BinningProcess, X: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """WoE values for `features`. Missing values use the WoE seen in training."""
    out = {}
    for col in features:
        values = prepare(X[[col]])[col].to_numpy()
        out[col] = process.get_binned_variable(col).transform(
            values, metric="woe", metric_missing="empirical"
        )
    return pd.DataFrame(out, index=X.index).astype(float)


def drop_correlated(woe: pd.DataFrame, max_corr: float) -> list[str]:
    """Columns must be ordered by IV (highest first): keep a feature only if it is
    not too correlated with any stronger feature already kept."""
    corr = woe.corr().abs()
    kept: list[str] = []
    for col in woe.columns:
        if all(corr.loc[col, k] <= max_corr for k in kept):
            kept.append(col)
    return kept


def drop_high_vif(woe: pd.DataFrame, max_vif: float) -> list[str]:
    """Remove the feature with the highest VIF until all are <= max_vif."""
    cols = list(woe.columns)
    while len(cols) > 1:
        # The diagonal of the inverse correlation matrix is the VIF. The tiny ridge keeps
        # exact linear combinations invertible, giving them a huge VIF instead of an error.
        corr = woe[cols].corr().to_numpy() + 1e-8 * np.eye(len(cols))
        vif = pd.Series(np.diag(np.linalg.inv(corr)), index=cols)
        if vif.max() <= max_vif:
            break
        cols.remove(vif.idxmax())
    return cols
