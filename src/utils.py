# src/utils.py
# Intuition: Small helpers to keep app.py tidy (column typing, metrics formatting, etc.).

from pathlib import Path
import pandas as pd

ARTIFACTS_DIR = Path("artifacts")


def ensure_artifacts_dir():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def get_categorical_numeric_cols(X: pd.DataFrame):
    # Treat object & category dtypes as categorical; the rest numeric
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()

    # Heuristic: Yes/No like fields become categorical
    for col in X.columns:
        if col not in cat_cols and col not in num_cols:
            if X[col].dtype == bool:
                cat_cols.append(col)
    return cat_cols, num_cols


def pretty_metrics(metrics: dict) -> dict:
    out = {}
    for k, v in metrics.items():
        if k == "R2":
            out[k] = f"{v:.3f}"
        else:
            out[k] = f"{v:,.2f}"
    return out
