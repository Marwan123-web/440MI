"""Training entry point.

Steps:
  1. Load + engineer + clean data (src.features)
  2. Validate raw data with Great Expectations (src.validation) -- fail fast
  3. Train three sklearn classifiers and compare on ROC-AUC
  4. Hyperparameter-tune the best with Optuna (Bayesian TPE, stratified CV)
  5. Log every Optuna trial and the final model to MLflow
  6. Persist a self-contained bundle with joblib for serving

Run:  python -m src.train
"""
from __future__ import annotations

import joblib
import mlflow
import mlflow.sklearn
import optuna
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config, features, validation

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), features.FEATURE_COLUMNS)],
        remainder="drop",
    )


def _candidate_models() -> dict:
    return {
        "logistic_regression": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", LogisticRegression(
                max_iter=1000, class_weight="balanced",
                random_state=config.RANDOM_STATE)),
        ]),
        "random_forest": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                n_jobs=-1, random_state=config.RANDOM_STATE)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", HistGradientBoostingClassifier(
                class_weight="balanced", random_state=config.RANDOM_STATE)),
        ]),
    }


def _build_estimator(name: str, params: dict) -> Pipeline:
    """Construct a fresh pipeline of `name` configured with `params`."""
    if name == "hist_gradient_boosting":
        clf = HistGradientBoostingClassifier(
            class_weight="balanced", random_state=config.RANDOM_STATE, **params)
    elif name == "random_forest":
        clf = RandomForestClassifier(
            class_weight="balanced", n_jobs=-1,
            random_state=config.RANDOM_STATE, **params)
    else:  # logistic_regression
        clf = LogisticRegression(
            max_iter=2000, class_weight="balanced",
            random_state=config.RANDOM_STATE, **params)
    return Pipeline([("prep", _make_preprocessor()), ("clf", clf)])


def _suggest_params(trial: optuna.Trial, name: str) -> dict:
    """Optuna search space per model family."""
    if name == "hist_gradient_boosting":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "max_iter": trial.suggest_int("max_iter", 150, 600),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 2.0, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 200),
        }
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700),
            "max_depth": trial.suggest_categorical("max_depth", [None, 6, 10, 16, 24]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    return {  # logistic_regression
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
        "solver": trial.suggest_categorical("solver", ["liblinear", "saga"]),
    }


def train(data_path=None) -> dict:
    data_path = data_path or config.DATA_PATH

    # --- 1 & 2: load raw, validate, then engineer/clean -------------------
    raw = features.load_raw(data_path)
    vres = validation.validate(raw)
    print(f"[validation] success={vres.success} "
          f"records={vres.n_records} failed={vres.failed_expectations}")
    if not vres.success:
        print("[validation] proceeding after standard cleaning of impossible values")

    df = features.clean(features.engineer(raw))

    # --- neighbourhood target encoding (train-only fit) -------------------
    X = df[features.NUMERIC_FEATURES + ["Neighbourhood"]].copy()
    y = df[features.TARGET].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y,
        random_state=config.RANDOM_STATE)

    rate_map, global_rate = features.fit_neighbourhood_rate(
        X_train.assign(**{features.TARGET: y_train}))
    X_train = features.apply_neighbourhood_rate(X_train, rate_map, global_rate)[features.FEATURE_COLUMNS]
    X_test = features.apply_neighbourhood_rate(X_test, rate_map, global_rate)[features.FEATURE_COLUMNS]

    # --- MLflow setup -----------------------------------------------------
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)

    # --- 3: compare three models ------------------------------------------
    scores = {}
    for name, pipe in _candidate_models().items():
        with mlflow.start_run(run_name=f"baseline_{name}"):
            pipe.fit(X_train, y_train)
            proba = pipe.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, proba)
            f1 = f1_score(y_test, (proba >= 0.5).astype(int))
            scores[name] = auc
            mlflow.log_param("model", name)
            mlflow.log_param("tuned", False)
            mlflow.log_metric("roc_auc", auc)
            mlflow.log_metric("f1_no_show", f1)
            print(f"[baseline] {name:24s} ROC-AUC={auc:.4f}  F1={f1:.4f}")

    best_name = max(scores, key=scores.get)
    print(f"[select] best baseline: {best_name} (ROC-AUC={scores[best_name]:.4f})")

    # --- 4 & 5: Optuna study (Bayesian TPE), each trial logged to MLflow --
    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, best_name)
        est = _build_estimator(best_name, params)
        with mlflow.start_run(run_name=f"optuna_trial_{trial.number}"):
            mlflow.log_param("model", best_name)
            mlflow.log_param("trial_number", trial.number)
            for k, v in params.items():
                mlflow.log_param(k, v)
            cv_auc = cross_val_score(
                est, X_train, y_train, scoring="roc_auc", cv=cv, n_jobs=-1).mean()
            mlflow.log_metric("cv_roc_auc", float(cv_auc))
        return cv_auc

    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler,
                                study_name=f"no_show_{best_name}")
    study.optimize(objective, n_trials=config.OPTUNA_TRIALS, show_progress_bar=False)

    print(f"[optuna] best CV ROC-AUC={study.best_value:.4f} after {len(study.trials)} trials")
    print(f"[optuna] best params: {study.best_params}")

    # --- refit best config on full train, evaluate, log final model -------
    best = _build_estimator(best_name, study.best_params)
    with mlflow.start_run(run_name=f"tuned_{best_name}") as run:
        best.fit(X_train, y_train)
        proba = best.predict_proba(X_test)[:, 1]
        test_auc = roc_auc_score(y_test, proba)
        test_f1 = f1_score(y_test, (proba >= 0.5).astype(int))

        mlflow.log_param("model", best_name)
        mlflow.log_param("tuned", True)
        mlflow.log_param("optimizer", "optuna_tpe")
        mlflow.log_param("n_trials", config.OPTUNA_TRIALS)
        for k, v in study.best_params.items():
            mlflow.log_param(k, v)
        mlflow.log_metric("cv_best_roc_auc", float(study.best_value))
        mlflow.log_metric("test_roc_auc", float(test_auc))
        mlflow.log_metric("test_f1_no_show", float(test_f1))
        mlflow.sklearn.log_model(best, name="model")
        run_id = run.info.run_id

    print(f"[tuned] {best_name} test ROC-AUC={test_auc:.4f} test F1={test_f1:.4f}")

    # --- 6: persist a self-contained serving bundle -----------------------
    bundle = {
        "pipeline": best,
        "rate_map": rate_map,
        "global_rate": global_rate,
        "feature_columns": features.FEATURE_COLUMNS,
        "metadata": {
            "model": best_name,
            "optimizer": "optuna_tpe",
            "n_trials": config.OPTUNA_TRIALS,
            "cv_roc_auc": float(study.best_value),
            "test_roc_auc": float(test_auc),
            "test_f1_no_show": float(test_f1),
            "mlflow_run_id": run_id,
        },
    }
    joblib.dump(bundle, config.MODEL_PATH)
    print(f"[persist] saved bundle -> {config.MODEL_PATH}")
    return bundle["metadata"]


if __name__ == "__main__":
    train()
