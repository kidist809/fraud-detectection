# Notebooks

| Notebook | Purpose | Status |
|---|---|---|
| `eda-fraud-data.ipynb` | EDA, geolocation merge, feature engineering, SMOTE for Fraud_Data.csv | ✅ Interim-1 |
| `eda-creditcard.ipynb` | EDA, scaling, SMOTE for creditcard.csv | ✅ Interim-1 |
| `feature-engineering.ipynb` | Documents and visualizes all engineered features | ✅ Interim-1 |
| `modeling.ipynb` | Baseline + ensemble model training and evaluation | 🔜 Interim-2 |
| `shap-explainability.ipynb` | SHAP global/local explanations and business recommendations | 🔜 Final |

## Running the notebooks

```bash
pip install -r ../requirements.txt
jupyter notebook
```

Datasets must be placed in `../data/raw/` before running:
- `Fraud_Data.csv`
- `IpAddress_to_Country.csv`
- `creditcard.csv`
