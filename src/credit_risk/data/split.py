"""Stratified train / validation / test split, shared by every model.

Only labelled applicants are used. The dataset has no application date, so an
out-of-time split is not possible. A fixed seed gives every model the same rows.
"""
from __future__ import annotations

from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.config import load_config


class Split(NamedTuple):
    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series


def split_frame(
    df: pd.DataFrame, target: str, test_size: float, valid_size: float, random_state: int
) -> Split:
    """test_size and valid_size are both fractions of the full data."""
    X, y = df.drop(columns=[target]), df[target].astype(int)
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_rest, y_rest, test_size=valid_size / (1 - test_size),
        stratify=y_rest, random_state=random_state,
    )
    return Split(X_train, X_valid, X_test, y_train, y_valid, y_test)


def load_split() -> Split:
    """Load features.parquet, indexed by applicant ID, and split it."""
    cfg = load_config()
    data = cfg["data"]
    df = pd.read_parquet(cfg["paths"]["features_file"])
    df = df[df["IS_TRAIN"] == 1].drop(columns=["IS_TRAIN"]).set_index(data["id_col"])
    return split_frame(
        df, data["target"], data["test_size"], data["valid_size"], data["random_state"]
    )
