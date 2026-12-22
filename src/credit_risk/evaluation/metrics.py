"""Credit-risk metrics. y_true: 1 = default. pd_hat: predicted probability of default.

TODO (Phase 5):
- decile table (bad rate per score decile)
- cost-based threshold selection, approval-rate vs bad-rate curve
- expected loss = PD * LGD * EAD
"""
from __future__ import annotations

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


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
