"""Gradio interface for manual testing, mounted onto FastAPI at /ui.

Reuses the same scoring path as the REST endpoint so the UI and API agree.
"""
from __future__ import annotations

import gradio as gr
import pandas as pd

from src import features


def _predict_fn(load_bundle):
    """Returns a Gradio callback bound to the API's bundle loader."""

    def fn(gender, scheduled_day, appointment_day, age, neighbourhood,
           scholarship, hipertension, diabetes, alcoholism, handcap, sms_received):
        bundle = load_bundle()
        if bundle is None:
            return "Model not loaded — run training first.", None
        raw = pd.DataFrame([{
            "Gender": gender,
            "ScheduledDay": pd.to_datetime(scheduled_day),
            "AppointmentDay": pd.to_datetime(appointment_day),
            "Age": int(age), "Neighbourhood": neighbourhood,
            "Scholarship": int(scholarship), "Hipertension": int(hipertension),
            "Diabetes": int(diabetes), "Alcoholism": int(alcoholism),
            "Handcap": int(handcap), "SMS_received": int(sms_received),
        }])
        eng = features.engineer(raw)
        eng = features.apply_neighbourhood_rate(
            eng, bundle["rate_map"], bundle["global_rate"])
        X = eng[bundle["feature_columns"]]
        proba = float(bundle["pipeline"].predict_proba(X)[:, 1][0])
        waiting = int(eng["WaitingDays"].iloc[0])
        verdict = "LIKELY NO-SHOW" if proba >= 0.5 else "likely to attend"
        return f"{verdict} (waiting {waiting} days)", round(proba, 4)

    return fn


def build_ui(load_bundle) -> gr.Blocks:
    fn = _predict_fn(load_bundle)
    with gr.Blocks(title="No-Show Prediction") as demo:
        gr.Markdown("# No-Show Prediction\nManual testing interface for the churn-style no-show model.")
        with gr.Row():
            with gr.Column():
                gender = gr.Dropdown(["F", "M"], value="F", label="Gender")
                scheduled = gr.Textbox("2016-04-29T18:38:08Z", label="Scheduled day")
                appointment = gr.Textbox("2016-05-20T00:00:00Z", label="Appointment day")
                age = gr.Number(value=28, label="Age", precision=0)
                neighbourhood = gr.Textbox("JARDIM DA PENHA", label="Neighbourhood")
            with gr.Column():
                scholarship = gr.Radio([0, 1], value=0, label="Scholarship")
                hipertension = gr.Radio([0, 1], value=0, label="Hipertension")
                diabetes = gr.Radio([0, 1], value=0, label="Diabetes")
                alcoholism = gr.Radio([0, 1], value=0, label="Alcoholism")
                handcap = gr.Number(value=0, label="Handcap (count)", precision=0)
                sms = gr.Radio([0, 1], value=1, label="SMS received")
        btn = gr.Button("Predict", variant="primary")
        verdict = gr.Textbox(label="Verdict")
        proba = gr.Number(label="No-show probability")
        btn.click(
            fn,
            inputs=[gender, scheduled, appointment, age, neighbourhood,
                    scholarship, hipertension, diabetes, alcoholism, handcap, sms],
            outputs=[verdict, proba],
        )
    return demo
