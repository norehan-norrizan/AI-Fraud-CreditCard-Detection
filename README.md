# AI Fraud Detection Demo

A machine learning portfolio project that detects credit card fraud using **XGBoost**, **SMOTE**, **SHAP**, and a live **Streamlit** dashboard.

Built by [Norehan Norrizan](https://github.com/norehan-norrizan) as a data science portfolio project.

---

## Screenshots

![Dashboard Overview](img1.png)
![SHAP Explanation](img2.png)

## Project Overview

Credit card fraud is rare — only **0.17%** of all transactions are fraudulent. This extreme imbalance makes it challenging for most models to catch fraud without flagging too many legitimate transactions.

This project tackles that with a full ML pipeline:

| Step | Tool | What it does |
|------|------|-------------|
| Fix imbalance | SMOTE | Creates synthetic fraud examples so the model trains on balanced data |
| Train model | XGBoost | Fast, accurate gradient-boosted tree model |
| Evaluate | Plotly | AUC-ROC, confusion matrix, precision-recall curve |
| Explain predictions | SHAP | Shows *why* the model flagged a transaction |
| Live dashboard | Streamlit | Upload CSV → instant fraud predictions + explanations |

---

## Dataset

**[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)**

- 284,807 transactions from European cardholders (September 2013)
- 30 features: `Time`, `V1`–`V28` (PCA-anonymised), `Amount`
- Target: `Class` — `0` = Legit, `1` = Fraud
- Fraud rate: **0.17%** (492 fraud out of 284,807)

> The dataset is not included in this repo due to size. Download `creditcard.csv` from Kaggle and place it in the project root.

---

## Project Structure

```
AI Fraud Detection Demo/
├── creditcard.csv          ← Kaggle dataset (download separately)
├── requirements.txt        ← All Python dependencies
├── train.py                ← Load data → SMOTE → XGBoost → save model
├── evaluate.py             ← AUC-ROC, confusion matrix, precision-recall
├── explain.py              ← SHAP waterfall charts for fraud predictions
├── app.py                  ← Streamlit dashboard (upload CSV → predictions)
└── artifacts/              ← Created after running train.py
    ├── model.pkl           ← Saved XGBoost model
    ├── scaler.pkl          ← Saved StandardScaler
    ├── X_test.csv          ← Test features
    └── y_test.csv          ← Test labels
```

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/norehan-norrizan/-AI-Fraud-Detection-Demo.git
cd "-AI-Fraud-Detection-Demo"
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project root folder.

---

## How to Run

Run the scripts **in order**:

### Step 1 — Train the model

```bash
python train.py
```

This loads the CSV, applies SMOTE, trains XGBoost, and saves the model to `artifacts/`.

Expected output:
```
Total rows: 284,807
Fraud cases: 492 (0.17%)
Applying SMOTE...
Training XGBoost model...
Saved: artifacts/model.pkl
```

---

### Step 2 — Evaluate the model

```bash
python evaluate.py
```

Opens three interactive Plotly charts in your browser:
- **ROC Curve** — expect AUC ≈ 0.98+
- **Confusion Matrix** — shows true/false positives and negatives
- **Precision-Recall Curve** — key metric for imbalanced problems

---

### Step 3 — Explain predictions with SHAP

```bash
python explain.py
```

Shows SHAP waterfall charts for 5 fraud transactions — which features pushed the model toward "fraud" (red) vs "legit" (blue).

---

### Step 4 — Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Upload any CSV with the same columns as `creditcard.csv` to get:
- Fraud probability for each row
- Colour-coded results table
- Per-row SHAP explanation chart

---

## Key Results

| Metric | Value |
|--------|-------|
| AUC-ROC | ~0.98 |
| Precision (Fraud) | ~0.93 |
| Recall (Fraud) | ~0.82 |
| F1-Score (Fraud) | ~0.87 |

> Exact numbers may vary slightly due to random seed effects.

---

## Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| pandas | 2.2.2 | Data loading and manipulation |
| scikit-learn | 1.4.2 | Train/test split, scaling, metrics |
| imbalanced-learn | 0.12.3 | SMOTE oversampling |
| xgboost | 2.0.3 | Gradient-boosted tree classifier |
| joblib | 1.4.2 | Saving and loading the model |
| shap | 0.45.1 | Model explainability |
| streamlit | 1.35.0 | Interactive web dashboard |
| plotly | 5.22.0 | Interactive evaluation charts |

---

## Author

**Norehan Norrizan**
[GitHub](https://github.com/norehan-norrizan) · [LinkedIn](https://linkedin.com/in/norehan-norrizan)

---

## License

This project is open-source for portfolio and educational purposes.
