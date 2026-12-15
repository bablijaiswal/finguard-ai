"""
sklearn / imbalanced-learn building blocks:
  * Winsorizer            - caps outliers using limits learned on the TRAIN set
  * build_preprocessor    - impute -> cap outliers -> scale (numeric)
                            impute -> one-hot encode        (categorical)
  * get_models            - Logistic Regression, Decision Tree, Gradient Boosting
  * make_pipeline         - preprocessing (+ optional SMOTE) + model in ONE object
"""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from .config import RANDOM_STATE

IMBALANCE_MODES = ("smote", "class_weight", "none")


# --------------------------------------------------------------------------- #
# Outlier handling
# --------------------------------------------------------------------------- #
class Winsorizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip each numeric column to its [lower, upper] percentile (learned in fit)."""

    def __init__(self, lower=1, upper=99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.low_ = np.nanpercentile(X, self.lower, axis=0)
        self.high_ = np.nanpercentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.low_, self.high_)


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def build_preprocessor(X) -> ColumnTransformer:
    """Numeric columns = numbers, everything else is treated as categorical."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),     # missing -> median
        ("winsorize", Winsorizer(1, 99)),                 # tame outliers
        ("scale", StandardScaler()),                      # mean 0, std 1
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),   # missing -> mode
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_steps, num_cols),
        ("cat", categorical_steps, cat_cols),
    ])


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class BalancedGradientBoosting(GradientBoostingClassifier):
    """GradientBoostingClassifier has no `class_weight`, so we add one via sample weights."""

    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight)


def get_models(imbalance: str = "smote", random_state: int = RANDOM_STATE) -> dict:
    cw = "balanced" if imbalance == "class_weight" else None
    gb_cls = BalancedGradientBoosting if imbalance == "class_weight" else GradientBoostingClassifier
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight=cw, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, class_weight=cw,
                                                random_state=random_state),
        "Gradient Boosting": gb_cls(n_estimators=200, learning_rate=0.05, max_depth=3,
                                    subsample=0.8, random_state=random_state),
    }


# Hyper-parameter grids used when you run `python train.py --tune`
PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
    "Decision Tree": {"model__max_depth": [3, 4, 5, 6, 8],
                      "model__min_samples_leaf": [10, 20, 50],
                      "model__criterion": ["gini", "entropy"]},
    "Gradient Boosting": {"model__n_estimators": [100, 200, 300],
                          "model__learning_rate": [0.03, 0.05, 0.1],
                          "model__max_depth": [2, 3, 4],
                          "model__subsample": [0.7, 0.85, 1.0]},
}


def make_pipeline(X, model, imbalance: str = "smote") -> ImbPipeline:
    """
    preprocessing -> (SMOTE, only while fitting) -> model.
    SMOTE sits INSIDE the pipeline so that during cross-validation it is applied to the
    training folds only. Predicting never touches SMOTE.
    """
    steps = [("prep", build_preprocessor(X))]
    if imbalance == "smote":
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", model))
    return ImbPipeline(steps)
