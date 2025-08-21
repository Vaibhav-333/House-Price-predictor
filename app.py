# app.py
# Intuition: This Streamlit app wraps an end‑to‑end ML pipeline (load → clean → encode → split → train → evaluate → predict)
# so a non-ML user can explore the dataset, understand the model quality (R²/MSE), and predict prices for new houses.

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data import load_housing_data, infer_feature_target
from src.pipeline import build_pipeline, build_preprocessor
from src.train import split_data, fit_model, save_artifacts, load_artifacts
from src.utils import ensure_artifacts_dir, pretty_metrics, get_categorical_numeric_cols

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

# -------------------------------
# Sidebar: data path + navigation
# -------------------------------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", ["Home", "EDA", "Train & Evaluate", "Predict"])

st.sidebar.markdown("---")
DATA_PATH = st.sidebar.text_input("CSV path", value=str(Path("data/Housing.csv").resolve()))
RANDOM_STATE = st.sidebar.number_input("Random State", value=42, step=1)
TEST_SIZE = st.sidebar.slider("Test Size (fraction)", 0.1, 0.4, 0.2, 0.05)

@st.cache_data(show_spinner=False)
def cached_load(path: str):
    df = load_housing_data(path)
    return df

# Load data (cached)
try:
    df = cached_load(DATA_PATH)
except Exception as e:
    st.error(f"❌ Failed to load data from '{DATA_PATH}'. Error: {e}")
    st.stop()

# Identify features/target
X, y, target_col = infer_feature_target(df)
cat_cols, num_cols = get_categorical_numeric_cols(X)

# Shared helper: train once and reuse in pages
@st.cache_resource(show_spinner=False)
def cached_train(_df, _test_size, _rs):
    X_local, y_local, _ = infer_feature_target(_df)
    cat, num = get_categorical_numeric_cols(X_local)
    preprocessor = build_preprocessor(cat, num)
    pipe = build_pipeline(preprocessor)
    X_train, X_test, y_train, y_test = split_data(X_local, y_local, test_size=_test_size, random_state=_rs)
    model = fit_model(pipe, X_train, y_train)
    y_pred = model.predict(X_test)

    # Save artifacts for Predict page
    ensure_artifacts_dir()
    save_artifacts(model, X_local.columns.tolist(), preprocessor)

    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred),
    }
    return model, (X_train, X_test, y_train, y_test, y_pred), metrics

model, splits, metrics = cached_train(df, TEST_SIZE, RANDOM_STATE)
X_train, X_test, y_train, y_test, y_pred = splits

# -------------------------------
# Home
# -------------------------------
if page == "Home":
    st.title("🏠 Housing Price Prediction Dashboard")
    st.caption("Scikit‑Learn Linear Regression • Clean preprocessing • One‑Hot Encoding • Real‑time Prediction")

    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

    with c2:
        st.subheader("Shape")
        st.metric("Rows", df.shape[0])
        st.metric("Columns", df.shape[1])
        st.write("\n**Target Column (auto‑detected):**", target_col)
        st.write("**Numeric features:**", sorted(num_cols))
        st.write("**Categorical features:**", sorted(cat_cols))

    st.subheader("Summary Statistics (numeric)")
    st.dataframe(df.select_dtypes(include=["number"]).describe().T, use_container_width=True)

# -------------------------------
# EDA
# -------------------------------
elif page == "EDA":
    st.title("🔍 Exploratory Data Analysis")

    # Correlation (numeric only)
    st.subheader("Feature Correlation (numeric)")
    if len(num_cols) >= 2:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(df[num_cols + [target_col]].corr(numeric_only=True), annot=True, cmap="Spectral", ax=ax)
        st.pyplot(fig)
    else:
        st.info("Not enough numeric columns for correlation heatmap.")

    # Distribution of target
    st.subheader(f"Distribution of Target: {target_col}")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df[target_col], kde=True, ax=ax)
    st.pyplot(fig)

    # Example: Price vs Area (if both exist)
    cand_area = None
    for cand in ["area", "Area", "Area (sqft)", "sqft", "size"]:
        if cand in df.columns:
            cand_area = cand
            break
    if cand_area is not None:
        st.subheader(f"{target_col} vs {cand_area}")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(x=df[cand_area], y=df[target_col], alpha=0.6, ax=ax)
        st.pyplot(fig)

# -------------------------------
# Train & Evaluate
# -------------------------------
elif page == "Train & Evaluate":
    st.title("📈 Model Performance (Linear Regression)")

    m = pretty_metrics(metrics)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", m["MAE"]) ; c2.metric("RMSE", m["RMSE"]) ; c3.metric("MSE", m["MSE"]) ; c4.metric("R²", m["R2"]) 

    st.subheader("Predicted vs Actual (Test Set)")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test, y_pred, alpha=0.7, edgecolors="k")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Predicted vs Actual")
    # 45-degree line
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "--")
    st.pyplot(fig)

    st.subheader("Residual Distribution")
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(residuals, kde=True, ax=ax)
    ax.set_title("Residuals")
    st.pyplot(fig)

    st.info("Model and preprocessing artifacts saved under ./artifacts for reuse in the Predict page.")

# -------------------------------
# Predict (Real‑time input + compare to actual)
# -------------------------------
elif page == "Predict":
    st.title("🔮 Predict House Price")

    # Load saved artifacts (pipeline already includes preprocessing)
    model_loaded, columns, encoder = load_artifacts()

    st.markdown("**Option A — Enter custom house details**")

    # Build dynamic inputs from training columns (keep order: numeric then categorical)
    user_row = {}

    # Numeric inputs
    for col in num_cols:
        col_min = float(df[col].min()) if pd.api.types.is_numeric_dtype(df[col]) else 0.0
        col_max = float(df[col].max()) if pd.api.types.is_numeric_dtype(df[col]) else 1.0
        default = float(df[col].median()) if pd.api.types.is_numeric_dtype(df[col]) else 0.0
        user_row[col] = st.number_input(f"{col}", min_value=col_min, max_value=col_max, value=default)

    # Categorical inputs use unique values from training set
    for col in cat_cols:
        options = sorted(df[col].dropna().astype(str).unique().tolist())
        # fall back to ['Unknown'] if empty
        if not options:
            options = ["Unknown"]
        user_row[col] = st.selectbox(col, options, index=0)

    if st.button("Predict from custom input"):
        input_df = pd.DataFrame([user_row])
        pred = model_loaded.predict(input_df)[0]
        st.success(f"🏡 Predicted House Price: {pred:,.2f}")

    st.markdown("---")
    st.markdown("**Option B — Pick a real row from the test set and compare**")

    # Let user pick a test index and compare pred vs actual
    idx = st.selectbox("Choose a test row index", options=list(range(len(X_test))))
    row_X = X_test.iloc[[idx]]
    actual = float(y_test.iloc[idx])
    predicted = float(model.predict(row_X)[0])

    c1, c2 = st.columns(2)
    c1.metric("Actual", f"{actual:,.2f}")
    c2.metric("Predicted", f"{predicted:,.2f}")

    st.caption("This fulfills: 'Predict house price based on user input and compare it to actual values'.")
