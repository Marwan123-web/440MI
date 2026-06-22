"""Tests for the FastAPI serving layer (src.api).

A session fixture trains a small model bundle on a data sample so the API has
something to load, pointing MODEL_PATH at a temp file via monkeypatching.
"""
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config, features


@pytest.fixture(scope="session")
def model_bundle_path(tmp_path_factory):
    """Train a quick logistic model on a sample and dump a serving bundle."""
    sample = features.build_training_frame(config.DATA_PATH).sample(
        4000, random_state=0).reset_index(drop=True)
    rate_map, global_rate = features.fit_neighbourhood_rate(sample)
    sample = features.apply_neighbourhood_rate(sample, rate_map, global_rate)
    X = sample[features.FEATURE_COLUMNS]
    y = sample[features.TARGET]

    pipe = Pipeline([
        ("prep", ColumnTransformer(
            [("num", StandardScaler(), features.FEATURE_COLUMNS)], remainder="drop")),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
    ]).fit(X, y)

    bundle = {
        "pipeline": pipe, "rate_map": rate_map, "global_rate": global_rate,
        "feature_columns": features.FEATURE_COLUMNS,
        "metadata": {"model": "logistic_regression_test", "test_roc_auc": None},
    }
    path = tmp_path_factory.mktemp("models") / "test_model.joblib"
    joblib.dump(bundle, path)
    return path


@pytest.fixture
def client(model_bundle_path, monkeypatch):
    # Point the API at our temp model and reset its cached bundle.
    import src.api as api
    monkeypatch.setattr(config, "MODEL_PATH", model_bundle_path)
    monkeypatch.setattr(api, "_BUNDLE", None)
    monkeypatch.setattr(api.config, "MODEL_PATH", model_bundle_path)
    return TestClient(api.app)


def test_health_reports_model_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_root_health_check(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_valid_schema(client):
    payload = {
        "gender": "F",
        "scheduled_day": "2016-04-29T18:38:08Z",
        "appointment_day": "2016-05-10T00:00:00Z",
        "age": 62, "neighbourhood": "JARDIM DA PENHA",
        "scholarship": 0, "hipertension": 1, "diabetes": 0,
        "alcoholism": 0, "handcap": 0, "sms_received": 1,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["no_show_probability"] <= 1.0
    assert body["waiting_days"] == 11
    assert isinstance(body["will_no_show"], bool)


def test_predict_rejects_bad_input(client):
    r = client.post("/predict", json={"gender": "X", "age": 999})
    assert r.status_code == 422  # pydantic validation error
