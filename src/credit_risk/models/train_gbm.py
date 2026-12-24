"""Phase 4 — Train the final LightGBM / XGBoost model with the tuned parameters.

1. Cross-validate on the training split at a low learning rate to get the number of trees.
2. Retrain on the whole training split with that many trees. The validation split is not
   used for early stopping, so it stays clean for PD calibration in Phase 5.
3. Compare with the same model using scale_pos_weight, on the validation split.

Usage (after tune_optuna):
    python -m credit_risk.models.train_gbm --model lightgbm
"""
from __future__ import annotations

import argparse
import json

import joblib
import mlflow

from credit_risk.config import load_config
from credit_risk.data.split import load_split
from credit_risk.evaluation.metrics import evaluate
from credit_risk.features.matrix import MatrixEncoder
from credit_risk.models.gbm import (
    LIBRARIES,
    GBMModel,
    cross_validate,
    fit_booster,
    predict_booster,
)
from credit_risk.tracking import setup_mlflow


def main() -> None:
    cfg = load_config()
    m = cfg["model"]
    reports = cfg["paths"]["reports_dir"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=LIBRARIES, required=True)
    library = parser.parse_args().model

    params_file = reports / f"best_params_{library}.json"
    if not params_file.exists():
        parser.error(f"run tune_optuna --model {library} first ({params_file.name} is missing)")
    tuned = json.loads(params_file.read_text(encoding="utf-8"))
    params = tuned["params"] | {"learning_rate": m["final_learning_rate"]}

    s = load_split()
    enc = MatrixEncoder.fit(s.X_train, cfg["scorecard"]["protected_features"])
    X = {"train": enc.transform(s.X_train), "valid": enc.transform(s.X_valid),
         "test": enc.transform(s.X_test)}
    y = {"train": s.y_train.to_numpy(), "valid": s.y_valid.to_numpy(), "test": s.y_test.to_numpy()}
    del s

    fold_aucs, n_trees = cross_validate(library, params, enc, X["train"], y["train"],
                                        m["cv_folds"], m["early_stopping_rounds"])
    cv_auc = sum(fold_aucs) / len(fold_aucs)
    print(f"{library}: CV AUC {cv_auc:.4f}, folds {[round(a, 4) for a in fold_aucs]}, "
          f"{n_trees} trees", flush=True)

    booster = fit_booster(library, params, enc, X["train"], y["train"], n_trees)
    metrics = {k: evaluate(y[k], predict_booster(booster, enc, X[k])) for k in X}
    for split, values in metrics.items():
        print(split, {k: round(v, 4) for k, v in values.items()}, flush=True)

    # Reweighting the bad class: ranking stays similar, but the PDs are no longer real
    ratio = float((y["train"] == 0).sum() / (y["train"] == 1).sum())
    weighted = fit_booster(library, params | {"scale_pos_weight": ratio}, enc,
                           X["train"], y["train"], n_trees)
    pd_valid = {"unweighted": predict_booster(booster, enc, X["valid"]),
                "weighted": predict_booster(weighted, enc, X["valid"])}
    weighting = {
        name: evaluate(y["valid"], p) | {"mean_pd": float(p.mean())} for name, p in pd_valid.items()
    }
    weighting["actual_default_rate"] = float(y["valid"].mean())
    print("scale_pos_weight check (valid):", json.dumps(weighting, indent=1))

    joblib.dump(GBMModel(library, enc, booster), cfg["paths"]["models_dir"] / f"{library}.joblib")
    metrics_file = reports / f"{library}_metrics.json"
    metrics_file.write_text(json.dumps({
        "model": library,
        "n_features": len(enc.features),
        "excluded_protected_features": cfg["scorecard"]["protected_features"],
        "params": params,
        "n_trees": n_trees,
        "cv_auc_folds": fold_aucs,
        "cv_auc_mean": cv_auc,
        "metrics": metrics,
        "scale_pos_weight_check_valid": weighting,
    }, indent=2), encoding="utf-8")

    setup_mlflow()
    with mlflow.start_run(run_name=f"{library}_final"):
        mlflow.set_tags({"stage": "final", "library": library})
        mlflow.log_params(params | {"n_trees": n_trees})
        mlflow.log_metrics({f"{k}_{n}": v for k, d in metrics.items() for n, v in d.items()}
                           | {"cv_auc": cv_auc})
        mlflow.log_artifact(str(metrics_file))


if __name__ == "__main__":
    main()
