"""
Explainability ("key risk drivers").

1) global_importance()    - which features matter most for a model overall
2) local_contributions()  - for EACH customer, which of their raw attributes push the
                            risk up or down.

local_contributions uses a simple, model-agnostic "what-if" idea (similar in spirit to SHAP):
    replace one attribute by the typical (median / most-common) customer value,
    re-score, and see how much the probability changes.
        contribution = P(original customer) - P(customer with that attribute made 'typical')
    positive  -> this attribute pushes risk UP
    negative  -> this attribute pushes risk DOWN
"""
import numpy as np
import pandas as pd

from .data import clean_data, engineer_features, raw_columns
from .config import TASKS


# --------------------------------------------------------------------------- #
# Global importance
# --------------------------------------------------------------------------- #
def _pretty(name: str) -> str:
    for prefix in ("num__", "cat__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def global_importance(pipeline, top_n: int = 15) -> list:
    """Returns [{feature, importance, signed}] sorted by importance (0-1 scaled)."""
    names = [_pretty(n) for n in pipeline.named_steps["prep"].get_feature_names_out()]
    model = pipeline.named_steps["model"]

    if hasattr(model, "coef_"):                       # Logistic Regression
        signed = model.coef_[0]
        raw = np.abs(signed)
    else:                                             # Decision Tree / Gradient Boosting
        raw = model.feature_importances_
        signed = raw

    scaled = raw / raw.sum() if raw.sum() > 0 else raw
    rows = [{"feature": n, "importance": float(i), "signed": float(s)}
            for n, i, s in zip(names, scaled, signed)]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows[:top_n]


# --------------------------------------------------------------------------- #
# Reference ("typical customer") used for the what-if drivers
# --------------------------------------------------------------------------- #
def build_reference(df_clean: pd.DataFrame, task: str) -> dict:
    ref = {}
    cfg = TASKS[task]
    for col in cfg["numeric"]:
        ref[col] = float(df_clean[col].median())
    for col in cfg["categorical"]:
        ref[col] = str(df_clean[col].mode(dropna=True).iloc[0])
    return ref


# --------------------------------------------------------------------------- #
# Local drivers
# --------------------------------------------------------------------------- #
def local_contributions(pipeline, df_raw: pd.DataFrame, task: str, reference: dict) -> pd.DataFrame:
    """
    Returns a DataFrame (same rows as df_raw, one column per raw attribute) with the
    probability change caused by each attribute.
    """
    df = clean_data(df_raw, task)
    cols = raw_columns(task)
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    X_raw = df[cols].copy()

    base = pipeline.predict_proba(engineer_features(X_raw, task))[:, 1]
    out = {}
    for c in cols:
        tmp = X_raw.copy()
        tmp[c] = reference[c]
        p_typical = pipeline.predict_proba(engineer_features(tmp, task))[:, 1]
        out[c] = base - p_typical
    return pd.DataFrame(out, index=df_raw.index)


def top_drivers_text(contrib: pd.DataFrame, df_raw: pd.DataFrame, task: str, k: int = 3) -> pd.Series:
    """Readable 'support_calls=5 (+12.0%) | late_payments=3 (+8.1%)' string for each row."""
    df = clean_data(df_raw, task)
    result = []
    for idx in contrib.index:
        row = contrib.loc[idx]
        top = row[row > 0.005].nlargest(k)             # only attributes that raise risk
        if top.empty:
            result.append("No strong risk-increasing factor")
            continue
        parts = []
        for col, val in top.items():
            raw_val = df.loc[idx, col] if col in df.columns else "n/a"
            if isinstance(raw_val, float):
                raw_val = f"{raw_val:,.2f}".rstrip("0").rstrip(".")
            parts.append(f"{col}={raw_val} (+{val * 100:.1f}pp)")
        result.append(" | ".join(parts))
    return pd.Series(result, index=contrib.index)
