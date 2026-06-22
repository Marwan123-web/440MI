# No-Show Prediction — MLOps Project

End-to-end MLOps project for the [Medical Appointment No-Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments)
dataset. Predicts the probability a patient misses their appointment
(`No-show == "Yes"`).

**Stack:** pandas, numpy, scikit-learn, Optuna, MLflow, FastAPI, uvicorn,
pydantic, python-dotenv, joblib, Great Expectations, Gradio, pytest, Docker,
GitHub Actions.

## Layout

```
no_show_ml/
├── src/
│   ├── config.py        # dotenv-backed settings
│   ├── features.py      # load / clean / feature engineering (shared by train + serve)
│   ├── validation.py    # Great Expectations data-quality suite
│   ├── train.py         # validate → compare 3 models → Optuna tune → MLflow → joblib
│   ├── schemas.py       # pydantic request/response models
│   ├── api.py           # FastAPI app (REST /predict + root / health check) with Gradio mounted at /ui
│   └── ui.py            # Gradio interface
├── tests/               # pytest: features, validation, API
├── Dockerfile           # containerized uvicorn service on :8000
├── .github/workflows/   # CI/CD: test → build → push to Docker Hub
├── requirements.txt
└── .env.example
```

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env

python -m src.train             # validate, Optuna-tune, log to MLflow, save bundle
pytest -q                       # run the test suite
uvicorn src.api:app --reload    # REST at /docs, root / health check, Gradio UI at /ui
mlflow ui --backend-store-uri sqlite:///mlflow.db   # view experiments

# Containerized
docker build -t no-show-prediction .
docker run -p 8000:8000 no-show-prediction
```

## Validation & hyperparameter tuning

**Validation** — `src/validation.py` defines a Great Expectations 1.x suite
(required columns, value ranges, allowed category sets), run on the raw data
before training. Pydantic enforces type-safety on inference requests at the API
boundary.

**Tuning** — `src/train.py` benchmarks Logistic Regression, Random Forest, and
HistGradientBoosting, selects the best by ROC-AUC, then runs an **Optuna** study
(TPE Bayesian sampler, stratified k-fold CV, scoring ROC-AUC). Every trial and
the final model are logged as MLflow runs.

## Results (test set)

HistGradientBoosting selected and tuned → **ROC-AUC ≈ 0.73**. `WaitingDays`
dominates: a long wait between booking and appointment sharply raises predicted
no-show probability; same-day appointments are rarely missed.
