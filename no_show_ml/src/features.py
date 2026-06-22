"""Data loading, cleaning, and feature engineering.

This module is the single source of truth for how raw appointment records become
model features. Both the training pipeline and the FastAPI serving layer import
from here so that the transformations are guaranteed to match.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Columns fed to the model (order matters for the sklearn pipeline)
NUMERIC_FEATURES = [
    "Age",
    "Scholarship",
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "AnyHandicap",
    "SMS_received",
    "WaitingDays",
    "Gender_M",
    "AppointmentDOW",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + ["NeighbourhoodRate"]
TARGET = "target"


def load_raw(path) -> pd.DataFrame:
    """Read the raw Kaggle CSV."""
    return pd.read_csv(path)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns. Pure / no fitting, safe to run on any batch.

    Produces WaitingDays, AppointmentDOW, Gender_M, AnyHandicap and, when the
    label is present, the binary `target` (1 == patient missed the appointment).
    """
    df = df.copy()
    df["ScheduledDay"] = pd.to_datetime(df["ScheduledDay"])
    df["AppointmentDay"] = pd.to_datetime(df["AppointmentDay"])

    df["WaitingDays"] = (
        df["AppointmentDay"].dt.normalize() - df["ScheduledDay"].dt.normalize()
    ).dt.days
    df["AppointmentDOW"] = df["AppointmentDay"].dt.dayofweek
    df["Gender_M"] = (df["Gender"] == "M").astype(int)
    df["AnyHandicap"] = (df["Handcap"] > 0).astype(int)

    if "No-show" in df.columns:
        df[TARGET] = (df["No-show"] == "Yes").astype(int)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop physically impossible records (negative age / negative wait)."""
    mask = (df["Age"] >= 0) & (df["WaitingDays"] >= 0)
    return df.loc[mask].reset_index(drop=True)


def fit_neighbourhood_rate(df: pd.DataFrame) -> tuple[dict, float]:
    """Target-encode Neighbourhood using ONLY the supplied (training) data.

    Returns the per-neighbourhood no-show rate mapping plus a global fallback
    for neighbourhoods unseen at serving time.
    """
    global_rate = float(df[TARGET].mean())
    rate_map = df.groupby("Neighbourhood")[TARGET].mean().to_dict()
    return rate_map, global_rate


def apply_neighbourhood_rate(df: pd.DataFrame, rate_map: dict, global_rate: float) -> pd.DataFrame:
    df = df.copy()
    df["NeighbourhoodRate"] = df["Neighbourhood"].map(rate_map).fillna(global_rate)
    return df


def build_training_frame(path):
    """Full offline path: load -> engineer -> clean. Returns a model-ready frame."""
    df = load_raw(path)
    df = engineer(df)
    df = clean(df)
    return df
