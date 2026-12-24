# Credit Risk Assessment and Loan Default Prediction

Probability-of-default (PD) modelling on the Home Credit Default Risk dataset, with
calibrated scores, SHAP/LIME explainability, Optuna tuning, fairness checks and a
RAG layer that drafts regulatory-style model validation reports.

> Status: work in progress. Results table is filled in as each phase completes.

## Results

Test split: 61,503 applicants that were not used for training, tuning or model choice.

| Model | AUC | Gini | KS | Brier | Defaulters in riskiest 10% |
|---|---|---|---|---|---|
| WoE Logistic Regression scorecard | 0.757 | 0.513 | 0.391 | 0.0682 | 33.4% |
| XGBoost (Optuna) | 0.783 | 0.566 | 0.431 | 0.0663 | 36.8% |
| **LightGBM (Optuna), selected** | 0.783 | 0.566 | 0.427 | 0.0662 | 36.9% |

- LightGBM beats the scorecard by 0.026 AUC (95% paired bootstrap interval 0.023 to 0.030).
- LightGBM and XGBoost are tied on test (gap -0.0001, interval -0.0013 to 0.0010).
  LightGBM was selected on cross-validation AUC (0.7900 vs 0.7896), a very small margin.
- Gender and family status are not model inputs.
- No class weighting: on validation it left AUC about the same but raised LightGBM's average
  predicted PD to 36.8%, against an actual default rate of 8.1%.

## Project structure

```
configs/          config.yaml (paths, split, business assumptions)
data/raw/         Kaggle CSVs (not committed)
data/processed/   DuckDB database, feature Parquet (not committed)
sql/              Feature-engineering SQL, one file per source table
notebooks/        EDA and exploration only
src/credit_risk/
  data/           Load CSVs into DuckDB, validation
  features/       Run SQL aggregations, WoE encoding, build feature table
  models/         Baseline LR, XGBoost, LightGBM, Optuna tuning
  evaluation/     AUC/Gini/KS, calibration, decile tables, fairness
  explain/        SHAP, LIME, reason codes
  monitoring/     PSI drift checks
  rag/            Ingest regulations + model artifacts, retrieve, generate report
  api/            FastAPI service (/predict, /report)
rag_corpus/       Regulatory PDFs (OSFI E-23, SR 11-7, CFPB 2022-03)
reports/          Generated figures, model card, validation report
tests/            Unit tests
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Optional extras: `pip install -e ".[rag,api]"`.

## Data

1. Accept the rules of the Kaggle competition **home-credit-default-risk**.
2. Download and unzip all CSVs into `data/raw/`.
3. Load them into DuckDB:

```powershell
python -m credit_risk.data.load_data
```

## Run the pipeline

```powershell
python -m credit_risk.features.build_features
python -m credit_risk.models.baseline_lr
python -m credit_risk.models.tune_optuna --model lightgbm
python -m credit_risk.models.train_gbm --model lightgbm
python -m credit_risk.models.tune_optuna --model xgboost
python -m credit_risk.models.train_gbm --model xgboost
python -m credit_risk.models.compare_models
```

Tuning is the slow part and can be stopped and resumed: finished trials are kept in `optuna.db`.
See all runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Roadmap

- [x] Phase 1 – Data setup and EDA
- [x] Phase 2 – SQL feature engineering
- [x] Phase 3 – WoE logistic regression scorecard
- [x] Phase 4 – XGBoost / LightGBM + Optuna + MLflow
- [ ] Phase 5 – PD calibration and business evaluation
- [ ] Phase 6 – SHAP / LIME / reason codes / fairness
- [ ] Phase 7 – RAG regulatory reporting layer
- [ ] Phase 8 – FastAPI, Docker, CI, PSI monitoring
- [ ] Phase 9 – Model card and documentation
