# train.py
# This script loads the credit card fraud dataset, fixes the imbalance
# using SMOTE (a technique that creates synthetic fraud examples),
# trains an XGBoost model, and saves it to disk.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib
import os

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("creditcard.csv")
print(f"  Total rows: {len(df):,}")
print(f"  Fraud cases: {df['Class'].sum():,} ({df['Class'].mean()*100:.2f}%)")

# ── 2. Split features (X) and label (y) ───────────────────────────────────────
# X = everything except the Class column
# y = just the Class column (0 = legit, 1 = fraud)
X = df.drop(columns=["Class"])
y = df["Class"]

# ── 3. Scale the Amount and Time columns ──────────────────────────────────────
# V1–V28 are already scaled (done by the dataset creators).
# Amount and Time are not, so we scale them so they don't dominate the model.
scaler = StandardScaler()
X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])

# ── 4. Train/test split ───────────────────────────────────────────────────────
# 80% of the data is used for training, 20% for testing.
# stratify=y ensures both splits keep the same fraud ratio.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining set: {len(X_train):,} rows")
print(f"Test set:     {len(X_test):,} rows")

# ── 5. Fix imbalance with SMOTE ───────────────────────────────────────────────
# SMOTE = Synthetic Minority Oversampling Technique.
# It creates new fake fraud examples so the model sees equal amounts of
# fraud vs. legit transactions during training.
print("\nApplying SMOTE to fix class imbalance...")
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
print(f"  After SMOTE — Legit: {(y_train_sm==0).sum():,}, Fraud: {(y_train_sm==1).sum():,}")

# ── 6. Train XGBoost model ────────────────────────────────────────────────────
# XGBoost is a powerful tree-based algorithm that wins many Kaggle competitions.
# eval_metric="logloss" is used because this is a binary classification problem.
print("\nTraining XGBoost model (this may take a minute)...")
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,       # use all CPU cores
)
# .values converts pandas DataFrame → numpy array (fixes XGBoost 3.x multi-thread bug)
model.fit(X_train_sm.values, y_train_sm.values)
print("  Training complete.")

# ── 7. Save everything to disk ────────────────────────────────────────────────
# We save the model and scaler so we don't have to retrain every time.
os.makedirs("artifacts", exist_ok=True)
joblib.dump(model, "artifacts/model.pkl")
joblib.dump(scaler, "artifacts/scaler.pkl")

# Save the test set so evaluate.py and explain.py can use the same data.
X_test.to_csv("artifacts/X_test.csv", index=False)
y_test.to_csv("artifacts/y_test.csv", index=False)

print("\nSaved: artifacts/model.pkl, artifacts/scaler.pkl")
print("Saved: artifacts/X_test.csv, artifacts/y_test.csv")
print("\nDone! Run evaluate.py next.")
