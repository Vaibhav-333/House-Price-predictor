# src/train.py
# Intuition: Keep training utilities separate so they can be reused from notebooks/CLI.

import json
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
COLUMNS_PATH = ARTIFACTS_DIR / "columns.json"
ENCODER_PATH = ARTIFACTS_DIR / "encoder.pkl"  # optional, for future reuse


def split_data(X: pd.DataFrame, y: pd.Series, test_size=0.2, random_state=42) -> Tuple:
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def fit_model(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    pipeline.fit(X_train, y_train)
    return pipeline


def save_artifacts(model: Pipeline, columns: list, preprocessor) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(COLUMNS_PATH, "w", encoding="utf-8") as f:
        json.dump({"columns": columns}, f, indent=2)
    # Save preprocessor separately in case we need it
    try:
        joblib.dump(preprocessor, ENCODER_PATH)
    except Exception:
        pass


def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model artifact not found. Please train the model first (Train & Evaluate tab).")
    model = joblib.load(MODEL_PATH)
    columns = []
    if COLUMNS_PATH.exists():
        with open(COLUMNS_PATH, "r", encoding="utf-8") as f:
            columns = json.load(f).get("columns", [])
    preproc = None
    if ENCODER_PATH.exists():
        try:
            preproc = joblib.load(ENCODER_PATH)
        except Exception:
            preproc = None
    return model, columns, preproc
