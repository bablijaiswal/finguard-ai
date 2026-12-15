"""
Creates realistic, MESSY, IMBALANCED demo datasets so the project runs offline.

    python generate_data.py              # writes data/churn_customers.csv + data/credit_customers.csv

The data deliberately contains problems you must clean in the practical:
  * missing values        * duplicate rows
  * extreme outliers      * a numeric column stored as text (blank strings)
  * imbalanced target     (~15% churn, ~9% default)

Want to use a REAL dataset instead? Download it (Kaggle / UCI), put the CSV in data/ and
edit src/config.py so the column names match. See README.md.
"""
import argparse
import os

import numpy as np
import pandas as pd

from src.data import engineer_features


def _calibrate(z: np.ndarray, rate: float) -> float:
    """Find the intercept that makes the average probability equal `rate`."""
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + mid)))).mean() > rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _make_messy(df: pd.DataFrame, rng, num_cols, cat_cols, outlier_cols, dup_frac=0.01):
    df = df.copy()
    n = len(df)
    # missing values
    for c in num_cols:
        df.loc[rng.random(n) < 0.03, c] = np.nan
    for c in cat_cols:
        df.loc[rng.random(n) < 0.02, c] = np.nan
    # extreme outliers (data-entry errors)
    for c in outlier_cols:
        idx = rng.choice(n, size=max(1, int(0.004 * n)), replace=False)
        df.loc[idx, c] = df.loc[idx, c] * rng.uniform(10, 25, size=len(idx))
    # duplicate rows
    dups = df.sample(int(dup_frac * n), random_state=int(rng.integers(1e6)))
    df = pd.concat([df, dups], ignore_index=True)
    return df.sample(frac=1, random_state=int(rng.integers(1e6))).reset_index(drop=True)


# --------------------------------------------------------------------------- #
def make_churn(n: int, seed: int, with_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    plan = rng.choice(["Basic", "Standard", "Premium"], n, p=[0.45, 0.35, 0.20])
    base_price = pd.Series(plan).map({"Basic": 30, "Standard": 60, "Premium": 100}).to_numpy()
    tenure = np.clip(rng.exponential(30, n) + 1, 1, 110).round().astype(int)
    monthly = np.clip(base_price + rng.normal(0, 8, n), 5, None).round(2)
    prev = np.clip(rng.poisson(45, n) * (base_price / 60) ** 0.3, 1, None).round().astype(int)
    txn3 = np.clip(prev * rng.normal(1.0, 0.35, n), 0, None).round().astype(int)

    df = pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(n)],
        "age": np.clip(rng.normal(42, 13, n), 18, 85).round().astype(int),
        "gender": rng.choice(["Male", "Female"], n),
        "region": rng.choice(["North", "South", "East", "West"], n),
        "plan_type": plan,
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": (monthly * tenure * rng.uniform(0.9, 1.1, n)).round(2),
        "num_products": np.clip(rng.poisson(1.8, n) + 1, 1, 6),
        "txn_count_3m": txn3,
        "txn_count_prev3m": prev,
        "avg_txn_value": np.round(rng.lognormal(np.log(50), 0.6, n), 2),
        "support_calls": rng.poisson(1.2, n),
        "late_payments": rng.poisson(0.6, n),
        "autopay": rng.choice(["Yes", "No"], n, p=[0.55, 0.45]),
        "credit_score": np.clip(rng.normal(670, 70, n), 300, 850).round().astype(int),
        "balance": np.round(rng.lognormal(np.log(15000), 1.0, n), 2),
    })

    # --- hidden "true" relationship used to create the target ---
    feat = engineer_features(df.drop(columns=["customer_id"]), "churn")
    z = (-0.035 * (df["tenure_months"] - 30)
         + 0.50 * df["support_calls"]
         + 0.45 * df["late_payments"]
         - 3.5 * feat["activity_change"]
         + 0.8 * (df["num_products"] == 1) + 0.7 * (df["num_products"] >= 4)
         + 0.9 * (df["plan_type"] == "Basic") - 0.5 * (df["plan_type"] == "Premium")
         + 0.8 * (df["autopay"] == "No")
         - 0.006 * (df["credit_score"] - 670)
         + 0.02 * (df["monthly_charges"] - 60)
         # non-linear / interaction effects (trees & boosting can learn these, plain LR cannot)
         + 1.3 * ((feat["activity_change"] < -0.3) & (df["tenure_months"] < 12))
         + 1.0 * ((df["support_calls"] >= 4) & (df["late_payments"] >= 2))
         + rng.normal(0, 0.3, n)).to_numpy()
    z = z + _calibrate(z, 0.15)
    p = 1 / (1 + np.exp(-z))
    df["churn"] = (rng.random(n) < p).astype(int)

    num_cols = ["age", "tenure_months", "monthly_charges", "total_charges", "num_products", "txn_count_3m",
                "txn_count_prev3m", "avg_txn_value", "support_calls", "late_payments", "credit_score", "balance"]
    df = _make_messy(df, rng, num_cols, ["gender", "region", "plan_type", "autopay"],
                     outlier_cols=["avg_txn_value", "balance"])
    # a numeric column stored as text with blanks (classic Telco-dataset problem)
    df["total_charges"] = df["total_charges"].astype(object)
    blank = rng.random(len(df)) < 0.005
    df.loc[blank, "total_charges"] = " "
    return df if with_target else df.drop(columns=["churn"])


# --------------------------------------------------------------------------- #
def make_credit(n: int, seed: int, with_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(38, 11, n), 21, 70).round().astype(int)
    income = np.round(rng.lognormal(np.log(55000), 0.5, n), 0)
    df = pd.DataFrame({
        "customer_id": [f"L{200000 + i}" for i in range(n)],
        "age": age,
        "income": income,
        "employment_type": rng.choice(["Salaried", "Self-employed", "Unemployed", "Retired"], n,
                                      p=[0.60, 0.20, 0.08, 0.12]),
        "home_ownership": rng.choice(["Rent", "Own", "Mortgage"], n, p=[0.40, 0.25, 0.35]),
        "loan_purpose": rng.choice(["Debt consolidation", "Home improvement", "Education", "Business",
                                    "Personal", "Medical"], n),
        "loan_amount": np.clip(np.round(rng.lognormal(np.log(15000), 0.8, n), 0), 1000, None),
        "loan_term_months": rng.choice([12, 24, 36, 48, 60], n),
        "interest_rate": np.clip(rng.normal(12, 4, n), 5, 30).round(2),
        "credit_utilization": np.clip(rng.beta(2, 3, n) * 1.1, 0, 1.5).round(3),
        "num_open_accounts": rng.poisson(5, n) + 1,
        "past_delinquencies": rng.poisson(0.5, n),
        "credit_history_years": (rng.uniform(0.2, 0.9, n) * (age - 18)).round(1),
    })
    df["existing_monthly_debt"] = (df["income"] / 12 * np.clip(rng.normal(0.2, 0.1, n), 0, 0.8)).round(0)

    feat = engineer_features(df.drop(columns=["customer_id"]), "credit")
    z = (5.0 * (feat["debt_to_income"] - 0.35)
         + 2.5 * (df["credit_utilization"] - 0.4)
         + 0.75 * df["past_delinquencies"]
         + 0.08 * (df["interest_rate"] - 12)
         - 0.08 * df["credit_history_years"]
         + 1.3 * (df["employment_type"] == "Unemployed") + 0.5 * (df["employment_type"] == "Self-employed")
         - 0.5 * (df["home_ownership"] == "Own")
         # non-linear / interaction effects
         + 1.4 * ((df["credit_utilization"] > 0.8) & (df["past_delinquencies"] >= 2))
         + 1.0 * (feat["debt_to_income"] > 0.6)
         + rng.normal(0, 0.3, n)).to_numpy()
    z = z + _calibrate(z, 0.09)
    p = 1 / (1 + np.exp(-z))
    df["default"] = (rng.random(n) < p).astype(int)

    num_cols = ["age", "income", "loan_amount", "loan_term_months", "interest_rate", "credit_utilization",
                "num_open_accounts", "past_delinquencies", "credit_history_years", "existing_monthly_debt"]
    df = _make_messy(df, rng, num_cols, ["employment_type", "home_ownership", "loan_purpose"],
                     outlier_cols=["income", "loan_amount"])
    return df if with_target else df.drop(columns=["default"])


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000, help="number of customers per dataset")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    os.makedirs("data", exist_ok=True)
    for name, fn, target in (("churn", make_churn, "churn"), ("credit", make_credit, "default")):
        full = fn(args.n, args.seed)
        full.to_csv(f"data/{name}_customers.csv", index=False)
        sample = fn(200, args.seed + 1, with_target=False)       # new customers, NO target column
        sample.to_csv(f"data/sample_{name}_upload.csv", index=False)
        rate = full[target].mean()
        print(f"{name:7s} -> {len(full)} rows, positive rate = {rate:.1%}  "
              f"(data/{name}_customers.csv, data/sample_{name}_upload.csv)")


if __name__ == "__main__":
    main()
