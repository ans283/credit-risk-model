"""Phase 3 — Logistic regression scorecard on WoE features.

Steps: bin on train -> keep IV >= min_iv -> drop correlated / high-VIF features ->
fit logistic regression, dropping wrong-sign and insignificant features -> convert
to points. No class weighting: it would inflate the predicted PDs.

Usage:
    python -m credit_risk.models.baseline_lr
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import joblib
import mlflow
import numpy as np
import pandas as pd
from optbinning import BinningProcess
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from credit_risk.config import PROJECT_ROOT, load_config
from credit_risk.data.split import load_split
from credit_risk.evaluation.metrics import evaluate
from credit_risk.features.woe import (
    drop_correlated,
    drop_high_vif,
    fit_binning,
    iv_table,
    transform_woe,
)


def fit_logit(woe: pd.DataFrame, y: pd.Series) -> LogisticRegression:
    # alpha is tiny, so this is effectively unpenalised and the p-values are valid
    return LogisticRegression(alpha=1e-6, max_iter=1000).fit(woe, y)


def p_values(model: LogisticRegression, woe: pd.DataFrame) -> pd.Series:
    """Wald test p-values from the inverse Hessian."""
    X = np.column_stack([np.ones(len(woe)), woe.to_numpy()])
    p = model.predict_proba(woe)[:, 1]
    cov = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)
    z = model.coef_[0] / np.sqrt(np.diag(cov))[1:]
    return pd.Series(2 * norm.sf(np.abs(z)), index=woe.columns)


def fit_with_checks(
    woe: pd.DataFrame, y: pd.Series, max_p: float
) -> tuple[LogisticRegression, list[str]]:
    """Refit, dropping one feature at a time, until every coefficient is negative
    (higher WoE = safer = lower PD) and significant."""
    cols = list(woe.columns)
    while cols:
        model = fit_logit(woe[cols], y)
        coef = pd.Series(model.coef_[0], index=cols)
        if coef.max() >= 0:
            cols.remove(coef.idxmax())
            continue
        pvals = p_values(model, woe[cols])
        if pvals.max() <= max_p:
            return model, cols
        cols.remove(pvals.idxmax())
    raise ValueError("no feature passed the sign and significance checks")


@dataclass
class Scorecard:
    binning: BinningProcess
    model: LogisticRegression
    features: list[str]
    base_score: float
    base_odds: float
    pdo: float

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        woe = transform_woe(self.binning, X, self.features)
        return self.model.predict_proba(woe)[:, 1]

    def pd_to_score(self, pd_hat) -> np.ndarray:
        """Higher score = safer. Every `pdo` points doubles the good:bad odds."""
        pd_hat = np.asarray(pd_hat)
        return self.offset + self.factor * np.log((1 - pd_hat) / pd_hat)

    def points_table(self) -> pd.DataFrame:
        """Points for each bin; an applicant's points add up to their score."""
        n = len(self.features)
        share = (self.offset - self.factor * self.model.intercept_[0]) / n
        rows = []
        for feature, coef in zip(self.features, self.model.coef_[0]):
            table = self.binning.get_binned_variable(feature).binning_table.build()
            table = table.drop(index="Totals")
            table = table[table["Count"] > 0]
            for _, r in table.iterrows():
                rows.append({
                    "feature": feature,
                    "bin": str(r["Bin"]),
                    "share_of_applicants": round(float(r["Count (%)"]), 4),
                    "default_rate": round(float(r["Event rate"]), 4),
                    "woe": round(float(r["WoE"]), 4),
                    "points": round(share - self.factor * coef * float(r["WoE"]), 1),
                })
        return pd.DataFrame(rows)


def select_and_fit(
    binning: BinningProcess, woe: pd.DataFrame, y: pd.Series, sc: dict
) -> tuple[Scorecard, dict[str, int]]:
    """`woe` holds the candidate features, columns sorted by IV, highest first."""
    uncorrelated = drop_correlated(woe, sc["max_correlation"])
    low_vif = drop_high_vif(woe[uncorrelated], sc["max_vif"])
    model, features = fit_with_checks(woe[low_vif], y, sc["max_p_value"])
    counts = {
        "iv_filter": woe.shape[1],
        "correlation_filter": len(uncorrelated),
        "vif_filter": len(low_vif),
        "final": len(features),
    }
    card = Scorecard(binning, model, features, sc["base_score"], sc["base_odds"], sc["pdo"])
    return card, counts


def main() -> None:
    cfg = load_config()
    sc = cfg["scorecard"]
    reports, models = cfg["paths"]["reports_dir"], cfg["paths"]["models_dir"]
    s = load_split()
    print(f"train {len(s.X_train):,} | valid {len(s.X_valid):,} | test {len(s.X_test):,}")

    binning = fit_binning(s.X_train, s.y_train)
    iv = iv_table(binning)
    strong = iv.loc[iv["iv"] >= sc["min_iv"], "name"].tolist()
    allowed = [f for f in strong if f not in sc["protected_features"]]

    woe_train = transform_woe(binning, s.X_train, strong)
    card, counts = select_and_fit(binning, woe_train[allowed], s.y_train, sc)
    print("features kept after each step:", counts)

    results = {
        "train": evaluate(s.y_train, card.predict_pd(s.X_train)),
        "valid": evaluate(s.y_valid, card.predict_pd(s.X_valid)),
        "test": evaluate(s.y_test, card.predict_pd(s.X_test)),
    }
    print(pd.DataFrame(results).T.round(4))

    # What does leaving out the protected features cost? (validation only)
    with_protected, _ = select_and_fit(binning, woe_train, s.y_train, sc)
    auc_protected = evaluate(s.y_valid, with_protected.predict_pd(s.X_valid))["auc"]
    used = [f for f in sc["protected_features"] if f in with_protected.features]
    print(f"valid AUC if protected features were allowed: {auc_protected:.4f} (would use {used})")

    coefs = pd.Series(card.model.coef_[0], index=card.features, name="coef")
    print(iv.set_index("name").join(coefs, how="inner")[["iv", "coef"]].round(3))

    iv.round(4).to_csv(reports / "iv_table.csv", index=False)
    card.points_table().to_csv(reports / "scorecard_points.csv", index=False)
    metrics_file = reports / "baseline_lr_metrics.json"
    metrics_file.write_text(json.dumps({
        "model": "WoE logistic regression scorecard",
        "features": card.features,
        "excluded_protected_features": sc["protected_features"],
        "feature_counts": counts,
        "metrics": results,
        "valid_auc_with_protected_features": auc_protected,
    }, indent=2), encoding="utf-8")
    joblib.dump(card, models / "scorecard.joblib")

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
    )
    mlflow.set_experiment("credit-risk")
    with mlflow.start_run(run_name="woe_logistic_scorecard"):
        mlflow.log_params({k: v for k, v in sc.items()} | {"n_features": len(card.features)})
        mlflow.log_metrics({f"{sp}_{m}": v for sp, d in results.items() for m, v in d.items()})
        mlflow.log_artifact(str(metrics_file))


if __name__ == "__main__":
    # Import under the real module name, so the saved scorecard can be loaded anywhere
    from credit_risk.models.baseline_lr import main as run  # noqa: PLW0406

    run()
