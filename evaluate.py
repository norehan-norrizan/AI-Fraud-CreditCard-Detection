# evaluate.py
# This script loads the saved model and test data, then shows three charts:
#   1. AUC-ROC curve   — how well the model separates fraud from legit
#   2. Confusion matrix — how many it got right vs. wrong
#   3. Precision-Recall curve — important for very imbalanced datasets

import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.subplots as sp
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    classification_report,
)

# ── 1. Load saved artifacts ────────────────────────────────────────────────────
print("Loading model and test data...")
model  = joblib.load("artifacts/model.pkl")
X_test = pd.read_csv("artifacts/X_test.csv")
y_test = pd.read_csv("artifacts/y_test.csv").squeeze()  # convert DataFrame → Series

# ── 2. Get predictions ─────────────────────────────────────────────────────────
# predict_proba gives a probability between 0 and 1.
# We use 0.5 as the cutoff: >= 0.5 → fraud.
y_prob  = model.predict_proba(X_test)[:, 1]   # probability of fraud
y_pred  = (y_prob >= 0.5).astype(int)

# ── 3. Print text scores ───────────────────────────────────────────────────────
roc_auc = roc_auc_score(y_test, y_prob)
ap      = average_precision_score(y_test, y_prob)
print(f"\nAUC-ROC Score:            {roc_auc:.4f}  (1.0 = perfect, 0.5 = random)")
print(f"Average Precision (AP):   {ap:.4f}  (important for imbalanced data)")
print("\nFull Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

# ── 4. Build interactive Plotly charts ────────────────────────────────────────
fig = sp.make_subplots(
    rows=1, cols=3,
    subplot_titles=[
        f"ROC Curve (AUC = {roc_auc:.3f})",
        "Confusion Matrix",
        f"Precision-Recall (AP = {ap:.3f})",
    ],
)

# --- Chart 1: ROC Curve -------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
fig.add_trace(go.Scatter(x=fpr, y=tpr, name="Model", line=dict(color="royalblue", width=2)), row=1, col=1)
fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash="dash", color="gray")), row=1, col=1)
fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
fig.update_yaxes(title_text="True Positive Rate",  row=1, col=1)

# --- Chart 2: Confusion Matrix ------------------------------------------------
cm     = confusion_matrix(y_test, y_pred)
labels = [["TN (Correct Legit)", "FP (Wrong — said Fraud)"],
          ["FN (Missed Fraud)",  "TP (Caught Fraud)"]]
annotations = [[f"{cm[i][j]}<br>{labels[i][j]}" for j in range(2)] for i in range(2)]

fig.add_trace(
    go.Heatmap(
        z=cm,
        x=["Predicted Legit", "Predicted Fraud"],
        y=["Actual Legit", "Actual Fraud"],
        text=annotations,
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=False,
    ),
    row=1, col=2,
)

# --- Chart 3: Precision-Recall Curve ------------------------------------------
precision, recall, _ = precision_recall_curve(y_test, y_prob)
fig.add_trace(
    go.Scatter(x=recall, y=precision, name="Model", line=dict(color="tomato", width=2)),
    row=1, col=3,
)
fig.update_xaxes(title_text="Recall",    row=1, col=3)
fig.update_yaxes(title_text="Precision", row=1, col=3)

# ── 5. Display ─────────────────────────────────────────────────────────────────
fig.update_layout(
    title_text="AI Fraud Detection — Model Evaluation",
    height=500,
    showlegend=False,
)
fig.show()
print("\nCharts opened in your browser.")
