"""Central configuration, loaded from environment variables via python-dotenv.

Copy `.env.example` to `.env` and adjust as needed; values below are sensible
defaults so the project runs out of the box.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads a .env file in the project root if present

# Project layout -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Files ----------------------------------------------------------------------
DATA_PATH = Path(os.getenv("DATA_PATH", DATA_DIR / "KaggleV2May2016.csv"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_DIR / "no_show_model.joblib"))

# MLflow ---------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT_DIR / 'mlflow.db'}")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "no_show_classification")

# Training -------------------------------------------------------------------
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
OPTUNA_TRIALS = int(os.getenv("OPTUNA_TRIALS", "40"))
CV_FOLDS = int(os.getenv("CV_FOLDS", "4"))
