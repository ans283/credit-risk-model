# Credit Risk Assessment and Loan Default Prediction

Probability-of-default (PD) modelling on the Home Credit Default Risk dataset, with
calibrated scores, SHAP/LIME explainability, Optuna tuning, fairness checks and a
RAG layer that drafts regulatory-style model validation reports.

> Status: work in progress. Results table is filled in as each phase completes.

## Results

| Model | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| WoE Logistic Regression scorecard | 0.757 | 0.513 | 0.391 | 0.0682 |
| XGBoost (Optuna) | – | – | – | – |
| LightGBM (Optuna) | – | – | – | – |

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

## Roadmap

- [ ] Phase 1 – Data setup and EDA
- [ ] Phase 2 – SQL feature engineering
- [ ] Phase 3 – WoE logistic regression scorecard
- [ ] Phase 4 – XGBoost / LightGBM + Optuna + MLflow
- [ ] Phase 5 – PD calibration and business evaluation
- [ ] Phase 6 – SHAP / LIME / reason codes / fairness
- [ ] Phase 7 – RAG regulatory reporting layer
- [ ] Phase 8 – FastAPI, Docker, CI, PSI monitoring
- [ ] Phase 9 – Model card and documentation
