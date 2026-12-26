"""Phase 5 — PD calibration: do the predicted PDs match real default rates?

Compares no calibration, Platt scaling and isotonic regression on the validation split,
which the model has never seen. Each method is scored out of fold, so none is judged on
rows it was fitted to. The simplest method that is not clearly worse than the best wins.

Usage (after compare_models):
    python -m credit_risk.models.calibrate
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from credit_risk.config import load_config
from credit_risk.data.split import load_split
from credit_risk.evaluation.metrics import calibration_metrics, logit

METHODS = ("none", "platt", "isotonic")  # simplest first


class Calibrator:
    def __init__(self, method: str):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        self.method = method

    def fit(self, p: np.ndarray, y: np.ndarray) -> Calibrator:
        if self.method == "platt":
            self.model_ = LogisticRegression(alpha=1e-6).fit(logit(p)[:, None], y)
        elif self.method == "isotonic":
            # Limits stop a group with no defaults from getting a PD of exactly 0
            self.model_ = IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3,
                                             out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        if self.method == "platt":
            return self.model_.predict_proba(logit(p)[:, None])[:, 1]
        if self.method == "isotonic":
            return self.model_.predict(p)
        return np.asarray(p, dtype=float)


def out_of_fold(method: str, p: np.ndarray, y: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    out = np.empty(len(y))
    for fit, score in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(p, y):
        out[score] = Calibrator(method).fit(p[fit], y[fit]).transform(p[score])
    return out


def choose_method(y: np.ndarray, preds: dict[str, np.ndarray]) -> str:
    """One-standard-error rule on log loss: `preds` is ordered simplest first."""
    loss = {m: -np.log(np.where(y == 1, p, 1 - p)) for m, p in preds.items()}
    best = min(loss, key=lambda m: loss[m].mean())
    for m in preds:
        gap = loss[m] - loss[best]
        if gap.mean() <= gap.std() / np.sqrt(len(y)):
            return m
    return best


@dataclass
class PDModel:
    """The final model: raw feature table in, calibrated PD out."""
    name: str
    base: object
    calibrator: Calibrator

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.transform(self.base.predict_pd(X))


def main() -> None:
    cfg = load_config()
    reports, models = cfg["paths"]["reports_dir"], cfg["paths"]["models_dir"]
    comparison = json.loads((reports / "model_comparison.json").read_text(encoding="utf-8"))
    name = comparison["chosen_model"]
    base = joblib.load(models / f"{name}.joblib")

    s = load_split()
    y_valid, y_test = s.y_valid.to_numpy(), s.y_test.to_numpy()
    p_valid, p_test = base.predict_pd(s.X_valid), base.predict_pd(s.X_test)
    del s

    preds = {m: out_of_fold(m, p_valid, y_valid, cfg["model"]["cv_folds"],
                            cfg["data"]["random_state"]) for m in METHODS}
    chosen = choose_method(y_valid, preds)
    valid = {m: calibration_metrics(y_valid, p) for m, p in preds.items()}

    model = PDModel(name, base, Calibrator(chosen).fit(p_valid, y_valid))
    test = {"before": calibration_metrics(y_test, p_test),
            "after": calibration_metrics(y_test, model.calibrator.transform(p_test))}

    print(f"validation, out of fold ({name}):")
    print(pd.DataFrame(valid).T.round(5).to_string())
    print(f"chosen: {chosen}\ntest:")
    print(pd.DataFrame(test).T.round(5).to_string())

    joblib.dump(model, models / "pd_model.joblib")
    (reports / "calibration.json").write_text(json.dumps({
        "model": name, "chosen_method": chosen, "valid_out_of_fold": valid, "test": test,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Import under the real module name, so the saved model can be loaded anywhere
    from credit_risk.models.calibrate import main as run  # noqa: PLW0406

    run()
