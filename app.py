# app.py
# Streamlit dashboard — run with:  streamlit run app.py
#
# What it does:
#   1. Let the user upload a CSV of transactions
#   2. Scale the Amount and Time columns (same way as training)
#   3. Predict fraud probability for every row
#   4. Show a colour-coded results table
#   5. Let the user click a row to see its SHAP explanation

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.graph_objects as go

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Fraud Detection",
    page_icon="🔍",
    layout="wide",
)

# ── Load model & scaler (cached so they only load once) ───────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load("artifacts/model.pkl")
    scaler = joblib.load("artifacts/scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

# ── Sidebar — app description ──────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 AI Fraud Detection")
    st.markdown("""
    **How to use:**
    1. Upload a CSV with the same columns as the Kaggle Credit Card Fraud dataset
       (`Time`, `V1`–`V28`, `Amount`; optionally `Class`)
    2. The model predicts a **fraud probability** for each row
    3. Click any row to see a SHAP explanation — which features drove that prediction

    ---
    **Model:** XGBoost trained on 284,807 transactions
    **Imbalance fix:** SMOTE oversampling
    **Dataset:** [Kaggle Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
    """)

# ── Main area ──────────────────────────────────────────────────────────────────
st.title("Credit Card Fraud Detection Dashboard")
st.markdown("Upload a transaction file to get fraud predictions with AI explanations.")

uploaded_file = st.file_uploader(
    "Upload transactions CSV",
    type="csv",
    help="Must contain columns: Time, V1–V28, Amount (Class is optional)",
)

if uploaded_file is None:
    # Show sample screenshot / instructions when no file is uploaded
    st.info("👆 Upload a CSV to begin. You can use a slice of `creditcard.csv` for testing.")
    st.stop()

# ── Read uploaded CSV ──────────────────────────────────────────────────────────
df_raw = pd.read_csv(uploaded_file)

required_cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
missing = [c for c in required_cols if c not in df_raw.columns]
if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

has_labels = "Class" in df_raw.columns

# ── Preprocess ─────────────────────────────────────────────────────────────────
X = df_raw[required_cols].copy()
X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])

# ── Predict ────────────────────────────────────────────────────────────────────
fraud_prob = model.predict_proba(X)[:, 1]   # probability of fraud (0 to 1)
fraud_flag = (fraud_prob >= 0.5).astype(int)

# ── Build results table ────────────────────────────────────────────────────────
results = df_raw[required_cols].copy()
results.insert(0, "Row #", range(1, len(results) + 1))
results.insert(1, "Fraud Probability", (fraud_prob * 100).round(2))
results.insert(2, "Prediction", ["🚨 FRAUD" if f else "✅ Legit" for f in fraud_flag])
if has_labels:
    results.insert(3, "Actual", ["Fraud" if c else "Legit" for c in df_raw["Class"]])

# ── Summary metrics ────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
col1.metric("Total Transactions", f"{len(results):,}")
col2.metric("Flagged as Fraud",   f"{fraud_flag.sum():,}",
            delta=f"{fraud_flag.mean()*100:.2f}% of total", delta_color="inverse")
col3.metric("Avg Fraud Probability", f"{fraud_prob.mean()*100:.2f}%")

st.divider()

# ── Colour-coded table ─────────────────────────────────────────────────────────
st.subheader("Prediction Results")
st.markdown("Rows with **🚨 FRAUD** are highlighted. Sort by *Fraud Probability* to see the riskiest.")

display_cols = ["Row #", "Fraud Probability", "Prediction"] + (["Actual"] if has_labels else []) + ["Amount", "Time"]

def color_rows(row):
    if row["Prediction"] == "🚨 FRAUD":
        return ["background-color: #ffe0e0"] * len(row)
    return [""] * len(row)

st.dataframe(
    results[display_cols].style.apply(color_rows, axis=1),
    use_container_width=True,
    height=400,
)

# ── SHAP explanation for a chosen row ─────────────────────────────────────────
st.divider()
st.subheader("SHAP Explanation — Why did the model flag this transaction?")
st.markdown("Select a row number to see which features influenced the fraud prediction.")

row_num = st.number_input(
    "Enter Row # to explain",
    min_value=1,
    max_value=len(results),
    value=1,
    step=1,
)

if st.button("Explain this transaction"):
    idx = row_num - 1   # convert 1-based to 0-based
    X_row = X.iloc[[idx]]

    with st.spinner("Computing SHAP values..."):
        explainer   = shap.TreeExplainer(model)
        shap_vals   = explainer.shap_values(X_row)[0]   # shape: (n_features,)

    # Build waterfall chart
    feature_names = required_cols
    pairs  = sorted(zip(feature_names, shap_vals), key=lambda x: abs(x[1]), reverse=True)
    top_n  = 12
    names  = [p[0] for p in pairs[:top_n]][::-1]
    values = [p[1] for p in pairs[:top_n]][::-1]
    colors = ["tomato" if v > 0 else "steelblue" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=names,
        orientation="h",
        marker_color=colors,
    ))
    fig.update_layout(
        title=f"Row #{row_num} — Fraud Probability: {fraud_prob[idx]*100:.1f}%",
        xaxis_title="SHAP value (positive = more fraud-like)",
        height=420,
        margin=dict(l=10, r=10, t=60, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("**Red bars** pushed the score toward FRAUD. **Blue bars** pushed it toward LEGIT. Longer = bigger impact.")
