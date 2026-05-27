# explain.py
# SHAP (SHapley Additive exPlanations) tells us WHY the model made each prediction.
# For each transaction it shows which features pushed it toward "fraud" (red) or
# "legit" (blue), and by how much.
#
# We look at 5 random transactions from the test set as examples.

import pandas as pd
import numpy as np
import joblib
import shap
import plotly.graph_objects as go

# ── 1. Load saved artifacts ────────────────────────────────────────────────────
print("Loading model and test data...")
model  = joblib.load("artifacts/model.pkl")
X_test = pd.read_csv("artifacts/X_test.csv")
y_test = pd.read_csv("artifacts/y_test.csv").squeeze()

# ── 2. Pick sample transactions ───────────────────────────────────────────────
# We take 5 fraud cases so the explanations are interesting.
# If fewer than 5 fraud cases exist in the test set, we take them all.
fraud_idx = y_test[y_test == 1].index.tolist()
sample_idx = fraud_idx[:5]
X_sample   = X_test.loc[sample_idx]
y_sample   = y_test.loc[sample_idx]

print(f"Explaining {len(X_sample)} fraud transaction(s)...")

# ── 3. Compute SHAP values ─────────────────────────────────────────────────────
# TreeExplainer is the fast SHAP method for tree-based models like XGBoost.
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)  # shape: (n_samples, n_features)

# ── 4. Show one Plotly waterfall chart per transaction ─────────────────────────
# A waterfall chart shows each feature as a bar:
#   Red  → pushed the model toward FRAUD
#   Blue → pushed the model toward LEGIT
for i, (idx, shap_row) in enumerate(zip(sample_idx, shap_values)):
    y_prob = model.predict_proba(X_sample.loc[[idx]])[:, 1][0]

    # Sort features by absolute SHAP value so the biggest drivers are on top.
    feature_names = X_test.columns.tolist()
    pairs = sorted(zip(feature_names, shap_row), key=lambda x: abs(x[1]), reverse=True)
    top_n = 10
    names  = [p[0] for p in pairs[:top_n]][::-1]   # reverse for bottom-up display
    values = [p[1] for p in pairs[:top_n]][::-1]

    colors = ["tomato" if v > 0 else "steelblue" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=names,
        orientation="h",
        marker_color=colors,
    ))
    fig.update_layout(
        title=f"Transaction #{idx} — Fraud Probability: {y_prob:.1%}<br>"
              f"<sup>Red = pushed toward FRAUD | Blue = pushed toward LEGIT</sup>",
        xaxis_title="SHAP value (impact on fraud score)",
        yaxis_title="Feature",
        height=400,
    )
    fig.show()
    print(f"  Chart {i+1}: Transaction #{idx}, fraud prob = {y_prob:.1%}")

print("\nDone. Each chart = one transaction. Bigger bars = more impact.")
