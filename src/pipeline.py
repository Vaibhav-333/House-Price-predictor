# src/pipeline.py
# Intuition: Use a robust preprocessing pipeline with imputers + OneHotEncoder for categoricals.
# Then wrap it with LinearRegression in a single Pipeline so training/prediction share identical logic.

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression


def build_preprocessor(cat_cols, num_cols):
    numeric = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ]
    )
    return preprocessor


def build_pipeline(preprocessor) -> Pipeline:
    model = LinearRegression()
    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])
    return pipe
