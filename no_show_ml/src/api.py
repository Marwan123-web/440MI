"""FastAPI serving layer.

Loads the joblib bundle produced by `src.train`, reconstructs model features
from raw request fields using the shared `src.features` logic, and returns a
no-show probability. Run:  uvicorn src.api:app --reload
"""
from __future__ import annotations

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src import config, features
from src.schemas import AppointmentRequest, HealthResponse, PredictionResponse

app = FastAPI(
    title="No-Show Prediction API",
    description="Predicts the probability a patient misses their appointment.",
    version="1.0.0",
)

# Loaded lazily so the API can boot (and report unhealthy) without a model.
_BUNDLE: dict | None = None
DEFAULT_THRESHOLD = 0.5


def _load_bundle() -> dict | None:
    global _BUNDLE
    if _BUNDLE is None and config.MODEL_PATH.exists():
        _BUNDLE = joblib.load(config.MODEL_PATH)
    return _BUNDLE


@app.on_event("startup")
def _startup() -> None:
    _load_bundle()


@app.get("/", response_model=HealthResponse)
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Root health check (also available at /health)."""
    bundle = _load_bundle()
    return HealthResponse(
        status="ok",
        model_loaded=bundle is not None,
        model_metadata=bundle["metadata"] if bundle else None,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(req: AppointmentRequest) -> PredictionResponse:
    bundle = _load_bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train it first.")

    # Build a one-row raw frame matching the training column names.
    raw = pd.DataFrame([{
        "Gender": req.gender,
        "ScheduledDay": req.scheduled_day,
        "AppointmentDay": req.appointment_day,
        "Age": req.age,
        "Neighbourhood": req.neighbourhood,
        "Scholarship": req.scholarship,
        "Hipertension": req.hipertension,
        "Diabetes": req.diabetes,
        "Alcoholism": req.alcoholism,
        "Handcap": req.handcap,
        "SMS_received": req.sms_received,
    }])

    eng = features.engineer(raw)
    eng = features.apply_neighbourhood_rate(eng, bundle["rate_map"], bundle["global_rate"])
    X = eng[bundle["feature_columns"]]

    proba = float(bundle["pipeline"].predict_proba(X)[:, 1][0])
    waiting = int(eng["WaitingDays"].iloc[0])
    return PredictionResponse(
        no_show_probability=round(proba, 4),
        will_no_show=proba >= DEFAULT_THRESHOLD,
        threshold=DEFAULT_THRESHOLD,
        waiting_days=waiting,
    )


# --- Gradio UI mounted at /ui --------------------------------------------
try:
    import gradio as gr

    from src.ui import build_ui

    _demo = build_ui(_load_bundle)
    app = gr.mount_gradio_app(app, _demo, path="/ui")
except Exception as exc:  # keep the REST API usable even if Gradio is absent
    print(f"[api] Gradio UI not mounted: {exc}")
