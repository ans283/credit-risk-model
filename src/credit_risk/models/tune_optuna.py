"""Phase 4 — Optuna hyperparameter search (TPE sampler + MedianPruner).

The objective is the mean cross-validated AUC on the TRAINING split. Validation and
test rows are never seen here. A trial whose running AUC falls below the median of
earlier trials is stopped after that fold. The search is saved in optuna.db, so an
interrupted run continues where it stopped.

Usage:
    python -m credit_risk.models.tune_optuna --model lightgbm
    python -m credit_risk.models.tune_optuna --model xgboost --trials 50
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import mlflow
import optuna

from credit_risk.config import PROJECT_ROOT, load_config
from credit_risk.data.split import load_split
from credit_risk.features.matrix import MatrixEncoder
from credit_risk.models.gbm import LIBRARIES, cross_validate
from credit_risk.tracking import setup_mlflow


def search_space(library: str, trial: optuna.Trial) -> dict:
    if library == "lightgbm":
        return {
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 1000, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.05, 0.8),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 50, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 100, log=True),
        }
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 200, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.05, 0.8),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 50, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
    }


def main() -> None:
    cfg = load_config()
    m = cfg["model"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=LIBRARIES, required=True)
    parser.add_argument("--trials", type=int, default=m["optuna_trials"],
                        help="total trials wanted, including ones already saved")
    args = parser.parse_args()

    s = load_split()
    enc = MatrixEncoder.fit(s.X_train, cfg["scorecard"]["protected_features"])
    X, y = enc.transform(s.X_train), s.y_train.to_numpy()
    del s
    gc.collect()
    setup_mlflow()

    def objective(trial: optuna.Trial) -> float:
        params = search_space(args.model, trial) | {"learning_rate": m["tune_learning_rate"]}

        def on_fold(fold: int, mean_auc: float) -> None:
            trial.report(mean_auc, fold)
            if trial.should_prune():
                raise optuna.TrialPruned

        aucs, trees = cross_validate(args.model, params, enc, X, y, m["cv_folds"],
                                     m["early_stopping_rounds"] // 2, on_fold=on_fold)
        trial.set_user_attr("n_trees", trees)
        return sum(aucs) / len(aucs)

    def log_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        auc = trial.value if trial.value is not None else float("nan")
        best = study.best_value if any(
            t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) else float("nan")
        print(f"trial {trial.number:>3} {trial.state.name:<8} auc {auc:.5f} best {best:.5f} "
              f"({trial.duration.total_seconds():.0f}s)", flush=True)
        with mlflow.start_run(run_name=f"{args.model}_trial_{trial.number}"):
            mlflow.set_tags({"stage": "tuning", "library": args.model, "state": trial.state.name})
            mlflow.log_params(trial.params)
            if trial.value is not None:
                mlflow.log_metric("cv_auc", trial.value)

    study = optuna.create_study(
        study_name=args.model,
        storage=f"sqlite:///{(PROJECT_ROOT / 'optuna.db').as_posix()}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg["data"]["random_state"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8),
    )
    finished = [t for t in study.trials if t.state.is_finished()]
    remaining = max(0, args.trials - len(finished))
    print(f"{args.model}: {len(finished)} trials already saved, running {remaining} more")
    t0 = time.time()
    study.optimize(objective, n_trials=remaining, callbacks=[log_trial])

    states = [t.state.name for t in study.trials]
    out = cfg["paths"]["reports_dir"] / f"best_params_{args.model}.json"
    out.write_text(json.dumps({
        "library": args.model,
        "tuning_cv_auc": study.best_value,
        "tuning_learning_rate": m["tune_learning_rate"],
        "trials_completed": states.count("COMPLETE"),
        "trials_pruned": states.count("PRUNED"),
        "params": study.best_params,
    }, indent=2), encoding="utf-8")
    print(f"[ok] best CV AUC {study.best_value:.5f} in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
