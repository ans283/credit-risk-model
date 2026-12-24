"""Phase 4 — Compare the scorecard, LightGBM and XGBoost on the same test applicants.

The best model is chosen on cross-validation AUC (training split only). The test split is
used only to report results, with a paired bootstrap to show how certain the gaps are.

Usage (after baseline_lr and train_gbm for both models):
    python -m credit_risk.models.compare_models
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from credit_risk.config import load_config
from credit_risk.data.split import load_split
from credit_risk.evaluation.metrics import evaluate
from credit_risk.models.gbm import LIBRARIES


def bootstrap_auc_gaps(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """AUC gap (first minus second) with a 95% interval for each pair.

    Every resample uses the same applicants for all models, so the noise they share
    cancels out and the interval is about the gap itself."""
    rng = np.random.default_rng(seed)
    aucs = {name: np.empty(n_boot) for name in preds}
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for name, p in preds.items():
            aucs[name][b] = roc_auc_score(y[idx], p[idx])
    out = {}
    for a, b in pairs:
        low, high = np.percentile(aucs[a] - aucs[b], [2.5, 97.5])
        out[f"{a} - {b}"] = {
            "auc_gap": float(roc_auc_score(y, preds[a]) - roc_auc_score(y, preds[b])),
            "ci_low": float(low),
            "ci_high": float(high),
        }
    return out


def default_capture(y: np.ndarray, p: np.ndarray, share: float = 0.10) -> float:
    """Share of all defaulters found in the riskiest `share` of applicants."""
    top = np.argsort(-p, kind="stable")[: int(len(y) * share)]
    return float(y[top].sum() / y.sum())


def main() -> None:
    cfg = load_config()
    reports, models = cfg["paths"]["reports_dir"], cfg["paths"]["models_dir"]
    s = load_split()
    y = s.y_test.to_numpy()
    preds = {name: joblib.load(models / f"{name}.joblib").predict_pd(s.X_test)
             for name in ("scorecard", *LIBRARIES)}
    del s

    cv = {lib: json.loads((reports / f"{lib}_metrics.json").read_text(encoding="utf-8"))
          ["cv_auc_mean"] for lib in LIBRARIES}
    chosen = max(cv, key=cv.get)

    table = {name: evaluate(y, p) | {"defaulters_in_riskiest_10pct": default_capture(y, p),
                                     "mean_pd": float(p.mean())}
             for name, p in preds.items()}
    gaps = bootstrap_auc_gaps(y, preds, [("lightgbm", "scorecard"), ("xgboost", "scorecard"),
                                         ("lightgbm", "xgboost")])
    print(pd.DataFrame(table).T.round(4).to_string())
    print(pd.DataFrame(gaps).T.round(4).to_string())
    print(f"chosen on CV AUC: {chosen} {({k: round(v, 4) for k, v in cv.items()})}")

    (reports / "model_comparison.json").write_text(json.dumps({
        "chosen_model": chosen,
        "cv_auc": cv,
        "test_metrics": table,
        "test_default_rate": float(y.mean()),
        "test_auc_gaps_95ci": gaps,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
