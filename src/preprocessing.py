"""Leakage-safe preprocessing pipelines.

All preprocessing (imputation, scaling) is wrapped inside sklearn Pipelines so
that statistics are fitted on training folds only. The PhiUSIIL dataset has no
missing values, but a median imputer is kept so the pipeline tolerates missing
values at inference time (e.g. partially filled CSV rows).
"""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def build_model_pipeline(model_name: str, config: dict, seed: int) -> Pipeline:
    """Return a full preprocessing + classifier pipeline.

    Numeric-only dataset, so preprocessing is imputation plus (for logistic
    regression only) standard scaling. Tree models receive unscaled features.
    """
    params = config["models"]
    steps = [("imputer", SimpleImputer(strategy="median"))]

    if model_name == "logistic_regression":
        steps.append(("scaler", StandardScaler()))
        clf = LogisticRegression(
            max_iter=params["logistic_regression"]["max_iter"],
            random_state=seed,
        )
    elif model_name == "decision_tree":
        clf = DecisionTreeClassifier(
            max_depth=params["decision_tree"]["max_depth"],
            random_state=seed,
        )
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=params["random_forest"]["n_estimators"],
            n_jobs=params["random_forest"]["n_jobs"],
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    steps.append(("clf", clf))
    return Pipeline(steps)


MODEL_NAMES = ["logistic_regression", "decision_tree", "random_forest"]

PRETTY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}
