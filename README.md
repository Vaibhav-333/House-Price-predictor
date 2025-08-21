# 🏡 House Price Predictor (Scikit‑Learn + Streamlit)

Predict house prices using a clean Scikit‑Learn **Linear Regression** pipeline with proper preprocessing and an interactive **Streamlit** app.

## ✅ What this covers (matches college brief)
- Load CSV via **pandas**
- Handle missing / non‑numeric data via **SimpleImputer**
- Encode categoricals (e.g., **location**) via **OneHotEncoder** (inside a **ColumnTransformer**)
- Split data with **train_test_split**
- Train **LinearRegression**
- Evaluate with **R²** and **Mean Squared Error** (also MAE, RMSE shown)
- Accept new inputs and **predict in real‑time**, plus **compare to actual** on a real test row

## 📁 Project Structure
```
house-price-predictor/
├── app.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── pipeline.py
│   ├── train.py
│   └── utils.py
├── artifacts/
├── data/
│   └── Housing.csv
├── requirements.txt
└── README.md
```

## 🚀 Quickstart
```bash
# 1) Create env
python -m venv .venv && source .venv/bin/activate  # (Windows) .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Put your CSV at data/Housing.csv

# 4) Run the app
streamlit run app.py
```

### Dataset Expectations
- Columns like `area`, `bedrooms`, `location`, `price` will be auto‑recognized.
- Target column is detected (tries `price`, `Price (Lakh)`, etc.; else last column).
- Categorical columns (e.g., `location`) are one‑hot encoded; numeric columns are median‑imputed.

## 🧪 Notes
- Artifacts (`model.pkl`, encoder, and `columns.json`) are saved in `./artifacts` after training.
- Use the **Predict** tab:
  - **Option A:** Enter custom values and get a predicted price
  - **Option B:** Choose a real row from the held‑out test set to compare **Actual vs Predicted**

## 📜 License
MIT
