# src/data.py
# Intuition: Cleanly load the CSV and auto-detect the target column (e.g., 'price' or similar).

from pathlib import Path
from typing import Union
import pandas as pd

# Default dataset path (overridable from the app sidebar)
DEFAULT_DATA_PATH = Path("data/Housing.csv")

LIKELY_TARGET_NAMES = [
    "price", "Price", "PRICE", "Price (Lakh)", "Price_Lakh",
]


def load_housing_data(path: Union[str, Path] = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load a CSV into a DataFrame with minimal fuss and safe dtype inference."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found at {path}")
    df = pd.read_csv(path)
    return df


def infer_feature_target(df: pd.DataFrame):
    """Infer target column by common names; everything else is treated as features.
    Falls back to the last column if no match found.
    """
    target_col = None
    for name in LIKELY_TARGET_NAMES:
        if name in df.columns:
            target_col = name
            break
    if target_col is None:
        # Heuristic: use the last column
        target_col = df.columns[-1]

    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y, target_col
