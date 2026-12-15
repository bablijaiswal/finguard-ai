"""
Central configuration for FinGuard AI.

Each "task" describes one dataset: which column is the target, which raw
columns exist, and how the input form in the app should look.

To plug in your OWN dataset (e.g. Kaggle Telco churn), add a new entry here,
list its columns under `numeric` / `categorical`, and (optionally) add a
feature-engineering function in src/data.py.
"""

TASKS = {
    # ------------------------------------------------------------------ #
    "churn": {
        "title": "Customer Churn",
        "event": "Churn",                     # word shown in the UI
        "target": "churn",                    # 1 = churned, 0 = stayed
        "id_col": "customer_id",
        "data_path": "data/churn_customers.csv",
        "sample_path": "data/sample_churn_upload.csv",
        "numeric": {
            "age":              dict(label="Age",                              min=18,  max=90,        default=40,      step=1),
            "tenure_months":    dict(label="Tenure (months)",                  min=0,   max=120,       default=24,      step=1),
            "monthly_charges":  dict(label="Monthly charges",                  min=0.0, max=500.0,     default=70.0,    step=1.0),
            "total_charges":    dict(label="Total charges",                    min=0.0, max=50000.0,   default=1700.0,  step=50.0),
            "num_products":     dict(label="Number of products held",          min=1,   max=6,         default=2,       step=1),
            "txn_count_3m":     dict(label="Transactions (last 3 months)",     min=0,   max=300,       default=40,      step=1),
            "txn_count_prev3m": dict(label="Transactions (previous 3 months)", min=0,   max=300,       default=45,      step=1),
            "avg_txn_value":    dict(label="Average transaction value",        min=0.0, max=5000.0,    default=60.0,    step=5.0),
            "support_calls":    dict(label="Support calls (last 6 months)",    min=0,   max=15,        default=1,       step=1),
            "late_payments":    dict(label="Late payments (last 12 months)",   min=0,   max=12,        default=0,       step=1),
            "credit_score":     dict(label="Credit score",                     min=300, max=850,       default=680,     step=1),
            "balance":          dict(label="Account balance",                  min=0.0, max=1000000.0, default=25000.0, step=500.0),
        },
        "categorical": {
            "gender":    dict(label="Gender",       options=["Male", "Female"],                 default="Male"),
            "region":    dict(label="Region",       options=["North", "South", "East", "West"], default="North"),
            "plan_type": dict(label="Plan type",    options=["Basic", "Standard", "Premium"],   default="Standard"),
            "autopay":   dict(label="Auto-pay on?", options=["Yes", "No"],                      default="Yes"),
        },
    },
    # ------------------------------------------------------------------ #
    "credit": {
        "title": "Loan Default (Credit Risk)",
        "event": "Default",
        "target": "default",                  # 1 = defaulted, 0 = repaid
        "id_col": "customer_id",
        "data_path": "data/credit_customers.csv",
        "sample_path": "data/sample_credit_upload.csv",
        "numeric": {
            "age":                   dict(label="Age",                            min=18,    max=80,        default=35,      step=1),
            "income":                dict(label="Annual income",                  min=0.0,   max=10000000.0, default=55000.0, step=1000.0),
            "loan_amount":           dict(label="Loan amount",                    min=500.0, max=2000000.0, default=15000.0, step=500.0),
            "loan_term_months":      dict(label="Loan term (months)",             min=6,     max=120,       default=36,      step=6),
            "interest_rate":         dict(label="Interest rate (%)",              min=1.0,   max=40.0,      default=12.0,    step=0.5),
            "credit_utilization":    dict(label="Credit utilization (0-1.5)",     min=0.0,   max=1.5,       default=0.4,     step=0.05),
            "num_open_accounts":     dict(label="Open credit accounts",           min=0,     max=30,        default=5,       step=1),
            "past_delinquencies":    dict(label="Past delinquencies",             min=0,     max=20,        default=0,       step=1),
            "credit_history_years":  dict(label="Credit history (years)",         min=0.0,   max=60.0,      default=8.0,     step=0.5),
            "existing_monthly_debt": dict(label="Existing monthly debt payments", min=0.0,   max=1000000.0, default=800.0,    step=50.0),
        },
        "categorical": {
            "employment_type": dict(label="Employment type", options=["Salaried", "Self-employed", "Unemployed", "Retired"], default="Salaried"),
            "home_ownership":  dict(label="Home ownership",  options=["Rent", "Own", "Mortgage"], default="Rent"),
            "loan_purpose":    dict(label="Loan purpose",    options=["Debt consolidation", "Home improvement", "Education", "Business", "Personal", "Medical"], default="Personal"),
        },
    },
}

# Default cut-offs that turn a probability into a risk band (editable in the app)
DEFAULT_LOW_CUTOFF = 0.30
DEFAULT_HIGH_CUTOFF = 0.60

RANDOM_STATE = 42
