"""Credit-risk metrics. y_true: 1 = default. pd_hat: predicted probability of default."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def gini(y_true, pd_hat) -> float:
    return 2 * roc_auc_score(y_true, pd_hat) - 1


def ks_statistic(y_true, pd_hat) -> float:
    """Largest gap between the cumulative score distributions of bads and goods."""
    fpr, tpr, _ = roc_curve(y_true, pd_hat)
    return float((tpr - fpr).max())


def evaluate(y_true, pd_hat) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(y_true, pd_hat)),
        "gini": float(gini(y_true, pd_hat)),
        "ks": ks_statistic(y_true, pd_hat),
        "pr_auc": float(average_precision_score(y_true, pd_hat)),
        "brier": float(brier_score_loss(y_true, pd_hat)),
    }


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def risk_table(y_true, pd_hat, n_groups: int = 10) -> pd.DataFrame:
    """Equal-sized groups from riskiest (1) to safest: predicted PD against actual rate."""
    y, p = np.asarray(y_true), np.asarray(pd_hat)
    rows = []
    for i, idx in enumerate(np.array_split(np.argsort(-p, kind="stable"), n_groups), start=1):
        actual = y[idx].mean()
        rows.append({
            "group": i,
            "applicants": len(idx),
            "defaults": int(y[idx].sum()),
            "mean_pd": p[idx].mean(),
            "actual_rate": actual,
            "actual_rate_se": np.sqrt(actual * (1 - actual) / len(idx)),
        })
    table = pd.DataFrame(rows)
    table["cum_share_of_defaults"] = table["defaults"].cumsum() / max(1, y.sum())
    return table


def calibration_metrics(y_true, pd_hat) -> dict[str, float]:
    """How close the PDs are to real default rates.

    `slope` is from regressing the outcome on logit(PD): 1 is ideal, below 1 means the
    PDs are too extreme, above 1 means they are too cautious."""
    y, p = np.asarray(y_true), np.asarray(pd_hat)
    table = risk_table(y, p)
    line = LogisticRegression(alpha=1e-6).fit(logit(p)[:, None], y)
    return {
        "mean_pd": float(p.mean()),
        "actual_rate": float(y.mean()),
        "slope": float(line.coef_[0, 0]),
        "ece": float(np.average((table["mean_pd"] - table["actual_rate"]).abs(),
                                weights=table["applicants"])),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }
