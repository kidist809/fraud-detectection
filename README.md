# Fraud Detection — Adey Innovations Inc.

End-to-end fraud detection system for e-commerce and bank credit card transactions.

## Project Structure

```
fraud-detection/
├── data/
│   ├── raw/            # Original datasets (git-ignored)
│   └── processed/      # Cleaned data & visualizations (git-ignored)
├── notebooks/
│   ├── eda-fraud-data.ipynb       # Task 1 — E-commerce EDA & preprocessing
│   ├── eda-creditcard.ipynb       # Task 1 — Credit card EDA & preprocessing
│   ├── feature-engineering.ipynb  # Task 1 — Feature documentation
│   ├── modeling.ipynb             # Task 2 — Model training (Interim-2)
│   └── shap-explainability.ipynb  # Task 3 — SHAP analysis (Final)
├── src/
│   └── preprocessing.py   # Reusable preprocessing utilities
├── tests/
├── models/
├── scripts/
├── requirements.txt
└── .gitignore
```

## Setup

```bash
git clone <repo-url>
cd fraud-detection
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

Place the raw datasets in `data/raw/`:
- `Fraud_Data.csv`
- `IpAddress_to_Country.csv`
- `creditcard.csv`

Then run notebooks in order:
```bash
jupyter notebook notebooks/eda-fraud-data.ipynb
jupyter notebook notebooks/eda-creditcard.ipynb
jupyter notebook notebooks/feature-engineering.ipynb
```

## Task 1 — Data Analysis & Preprocessing (Interim-1)

### Data Cleaning
- No missing values found in either dataset after initial inspection.
- Duplicates removed from both datasets.
- `signup_time` and `purchase_time` parsed as datetime.

### Geolocation Integration
IP addresses are converted to 32-bit integers and matched against IP range bounds in `IpAddress_to_Country.csv` using `pandas.merge_asof` — an efficient sorted range join. IPs that fall outside any range are labeled `"Unknown"`.

### Feature Engineering (Fraud_Data.csv)

| Feature | Description | Fraud Signal |
|---|---|---|
| `time_since_signup` | Hours between signup and purchase | Short gaps (< 1 h) strongly predict fraud |
| `hour_of_day` | Hour of the purchase | Fraud peaks at 00:00–04:00 (bot activity) |
| `day_of_week` | Day of the week | Subtle weekend pattern differences |
| `user_tx_count` | Cumulative purchases per user | High counts signal account takeover |
| `tx_velocity` | Transactions per day of account life | Velocity fraud detection |
| `country` | Derived from IP range lookup | Geolocation mismatch is a fraud signal |

### Class Imbalance

Both datasets are highly imbalanced:

| Dataset | Legit | Fraud | Fraud % |
|---|---|---|---|
| Fraud_Data.csv | ~90,000+ | ~14,000 | ~9.4% |
| creditcard.csv | ~284,315 | 492 | 0.17% |

**Resampling strategy: SMOTE applied on training set only.**

Justification: SMOTE synthesizes new minority-class samples in feature space rather than simply duplicating existing ones, reducing overfitting compared to naive oversampling. It's applied exclusively to the training split to prevent data leakage into evaluation.

### Evaluation Metrics

Overall accuracy is misleading on imbalanced data (a classifier predicting all-legit achieves >99% accuracy on creditcard). We use:
- **AUC-PR** (Area Under Precision-Recall Curve) — primary metric
- **F1-Score** — harmonic mean of precision and recall
- **Confusion Matrix** — for direct inspection of TP/FP/TN/FN counts

## Task 2 — Model Building (Interim-2)
_Coming in Interim-2 submission._

## Task 3 — SHAP Explainability (Final)
_Coming in Final submission._

## Submission Timeline

| Milestone | Date | Status |
|---|---|---|
| Interim-1 | Sun 07 Jun 2026 | ✅ |
| Interim-2 | Sun 14 Jun 2026 | 🔜 |
| Final | Tue 16 Jun 2026 | 🔜 |
