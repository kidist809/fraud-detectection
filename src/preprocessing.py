import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


# ── IP helpers ────────────────────────────────────────────────────────────────

def ip_to_int(ip_val):
    """Convert IP to integer. Handles both float values (Fraud_Data.csv) and dotted-decimal strings."""
    try:
        f = float(ip_val)
        # If the value is already a large integer-like float, return it directly
        if f > 65536:
            return int(f)
        # Otherwise treat as dotted-decimal string
        parts = str(ip_val).split(".")
        return sum(int(p) << (8 * (3 - i)) for i, p in enumerate(parts))
    except Exception:
        return np.nan


def merge_ip_country(fraud_df: pd.DataFrame, ip_df: pd.DataFrame) -> pd.DataFrame:
    """Range-based IP → country merge using merge_asof."""
    fraud = fraud_df.copy()
    fraud["ip_int"] = fraud["ip_address"].apply(ip_to_int)

    ip = ip_df.copy()
    ip["lower_int"] = ip["lower_bound_ip_address"].apply(ip_to_int)
    ip["upper_int"] = ip["upper_bound_ip_address"].apply(ip_to_int)
    ip_sorted = ip.sort_values("lower_int").reset_index(drop=True)

    fraud_sorted = fraud.sort_values("ip_int").reset_index(drop=True)

    merged = pd.merge_asof(
        fraud_sorted,
        ip_sorted[["lower_int", "upper_int", "country"]],
        left_on="ip_int",
        right_on="lower_int",
        direction="backward",
    )
    # Drop rows where ip_int exceeds matched upper bound
    merged.loc[merged["ip_int"] > merged["upper_int"], "country"] = "Unknown"
    merged["country"] = merged["country"].fillna("Unknown")
    return merged.drop(columns=["lower_int", "upper_int"])


# ── Feature engineering ───────────────────────────────────────────────────────

def engineer_fraud_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal and velocity features to Fraud_Data."""
    df = df.copy()
    df["signup_time"] = pd.to_datetime(df["signup_time"])
    df["purchase_time"] = pd.to_datetime(df["purchase_time"])

    df["time_since_signup"] = (
        df["purchase_time"] - df["signup_time"]
    ).dt.total_seconds() / 3600  # hours

    df["hour_of_day"] = df["purchase_time"].dt.hour
    df["day_of_week"] = df["purchase_time"].dt.dayofweek

    # Transaction velocity: count of purchases per user up to current row
    df = df.sort_values("purchase_time")
    df["user_tx_count"] = df.groupby("user_id").cumcount() + 1

    # Velocity: transactions per user per day (total / days active)
    df["days_active"] = df["time_since_signup"] / 24
    df["tx_velocity"] = df["user_tx_count"] / df["days_active"].clip(lower=1/24)

    return df


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess_fraud_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and encode Fraud_Data after feature engineering."""
    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna(subset=["class"])

    cat_cols = ["source", "browser", "sex", "country"]
    existing_cats = [c for c in cat_cols if c in df.columns]
    df = pd.get_dummies(df, columns=existing_cats, drop_first=False)

    drop_cols = ["user_id", "device_id", "ip_address", "signup_time",
                 "purchase_time", "ip_int"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    num_cols = ["purchase_value", "age", "time_since_signup",
                "user_tx_count", "tx_velocity"]
    existing_nums = [c for c in num_cols if c in df.columns]
    scaler = StandardScaler()
    df[existing_nums] = scaler.fit_transform(df[existing_nums])

    return df


def preprocess_creditcard(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and scale creditcard data."""
    df = df.copy()
    df = df.drop_duplicates()
    scaler = StandardScaler()
    df[["Time", "Amount"]] = scaler.fit_transform(df[["Time", "Amount"]])
    return df


# ── Resampling ────────────────────────────────────────────────────────────────

def apply_smote(X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    """Apply SMOTE oversampling."""
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res)


def apply_undersampling(X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    """Apply random undersampling."""
    rus = RandomUnderSampler(random_state=random_state)
    X_res, y_res = rus.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res)
