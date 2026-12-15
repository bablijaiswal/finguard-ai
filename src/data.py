"""
Data cleaning + feature engineering.

These are STATELESS steps (they never learn anything from the data), so they can be
applied safely to the full dataset, to an uploaded CSV, or to a single customer.

Steps that LEARN from data (imputation values, outlier limits, scaling, one-hot
categories) live inside the sklearn Pipeline in src/pipeline.py so they are fitted
on the training set only -> no data leakage.
"""
import numpy as np
import pandas as pd

from .config import TASKS


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def raw_columns(task: str) -> list:
    """Raw input columns the model expects (numeric first, then categorical)."""
    cfg = TASKS[task]
    return list(cfg["numeric"].keys()) + list(cfg["categorical"].keys())


def missing_columns(df: pd.DataFrame, task: str) -> list:
    """Which expected raw columns are absent from an uploaded file?"""
    cols = {c.strip() for c in df.columns}
    return [c for c in raw_columns(task) if c not in cols]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """a / b where division by zero gives NaN instead of inf."""
    out = a / b.where(b != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def encode_target(y: pd.Series) -> pd.Series:
    """Turn Yes/No, True/False, 1/0, 'Churn'... into clean 0/1 integers."""
    if y.dtype == bool:
        return y.astype(int)
    if pd.api.types.is_numeric_dtype(y):
        return y.astype(int)
    mapping = {"yes": 1, "y": 1, "true": 1, "1": 1, "churn": 1, "churned": 1, "default": 1,
               "no": 0, "n": 0, "false": 0, "0": 0, "stayed": 0, "retained": 0}
    return y.astype(str).str.strip().str.lower().map(mapping).astype("Int64")


# --------------------------------------------------------------------------- #
# 1) CLEANING
# --------------------------------------------------------------------------- #
def clean_data(df: pd.DataFrame, task: str, drop_duplicates: bool = False) -> pd.DataFrame:
    """
    - strip column names / whitespace in text values, blank strings -> NaN
    - force numeric columns to numeric (e.g. total_charges stored as text " ")
    - impossible negative values -> NaN (imputed later)
    - optionally drop duplicate rows (use this when TRAINING, not when scoring)
    """
    cfg = TASKS[task]
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    for col in cfg["categorical"]:
        if col in df.columns:
            s = df[col].astype("object")
            s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
            s = s.replace({"": np.nan})
            df[col] = s

    for col in cfg["numeric"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").astype(float)
            df[col] = s.where(s >= 0)          # negatives are invalid for all our columns

    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# 2) FEATURE ENGINEERING
# --------------------------------------------------------------------------- #
def _engineer_churn(X: pd.DataFrame) -> pd.DataFrame:
    # Is the customer becoming less active? (negative = activity dropped)
    X["activity_change"] = (X["txn_count_3m"] - X["txn_count_prev3m"]) / (X["txn_count_prev3m"] + 1)
    # Total value moved in the last 3 months
    X["txn_value_3m"] = X["txn_count_3m"] * X["avg_txn_value"]
    # Balance spread across products
    X["balance_per_product"] = _safe_div(X["balance"], X["num_products"])
    # Loyalty bucket (binned feature)
    tenure_group = pd.cut(X["tenure_months"], bins=[-np.inf, 12, 36, np.inf], labels=["New", "Mid", "Loyal"])
    X["tenure_group"] = tenure_group.astype("object")
    # Count of simple warning signs
    flags = (X["support_calls"] >= 3).astype(float) + (X["late_payments"] >= 2).astype(float) \
        + (X["autopay"] == "No").astype(float)
    X["warning_flags"] = flags
    return X


def _installment(X: pd.DataFrame) -> pd.Series:
    """Approximate monthly instalment: principal + simple interest, spread over the term."""
    years = X["loan_term_months"] / 12
    total = X["loan_amount"] * (1 + X["interest_rate"] / 100 * years)
    return _safe_div(total, X["loan_term_months"])


def _engineer_credit(X: pd.DataFrame) -> pd.DataFrame:
    monthly_income = X["income"] / 12
    emi = _installment(X)
    X["monthly_installment"] = emi
    X["loan_to_income"] = _safe_div(X["loan_amount"], X["income"])
    X["installment_to_income"] = _safe_div(emi, monthly_income)
    # Debt-to-income: (existing debt + new instalment) / monthly income
    X["debt_to_income"] = _safe_div(X["existing_monthly_debt"] + emi, monthly_income)
    X["delinq_per_year"] = X["past_delinquencies"] / (X["credit_history_years"] + 1)
    X["high_utilization"] = (X["credit_utilization"] > 0.7).astype(float).where(X["credit_utilization"].notna())
    age_group = pd.cut(X["age"], bins=[-np.inf, 25, 35, 50, np.inf],
                       labels=["Young", "Early-career", "Mid-career", "Senior"])
    X["age_group"] = age_group.astype("object")
    return X


_ENGINEERS = {"churn": _engineer_churn, "credit": _engineer_credit}


def engineer_features(X_raw: pd.DataFrame, task: str) -> pd.DataFrame:
    """Add derived columns to a frame that already holds the (cleaned) raw columns."""
    X = X_raw.copy()
    X = _ENGINEERS[task](X)
    return X.replace([np.inf, -np.inf], np.nan)


def prepare(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """
    Full stateless preparation: clean -> make sure every expected column exists ->
    keep only model columns -> engineer features.
    This is the SINGLE function used for training, bulk upload and single-customer scoring.
    """
    df = clean_data(df, task)
    for col in raw_columns(task):
        if col not in df.columns:
            df[col] = np.nan           # missing columns are imputed by the pipeline
    X_raw = df[raw_columns(task)].copy()
    return engineer_features(X_raw, task)


def load_training_data(path: str, task: str):
    """Read CSV -> clean (drop duplicates) -> return X (features) and y (0/1 target)."""
    cfg = TASKS[task]
    df = pd.read_csv(path)
    df = clean_data(df, task, drop_duplicates=True)
    df = df.dropna(subset=[cfg["target"]])
    y = encode_target(df[cfg["target"]]).astype(int)
    X = prepare(df, task)
    return X, y, df
