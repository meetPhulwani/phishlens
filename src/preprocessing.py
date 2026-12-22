"""Leakage-safe preprocessing and model pipelines for PhishLens.

Includes:
1. Tabular model pipelines for PhiUSIIL dataset features (imputation, scaling, classifiers).
2. URL-string model pipelines:
   - Character n-gram TF-IDF + Calibrated Logistic Regression (Recommended primary)
   - Word/token n-gram TF-IDF + Logistic Regression
   - Enriched lexical features + Random Forest
   - Hybrid (Lexical + Character n-grams) pipeline
"""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_model_pipeline(model_name: str, config: dict, seed: int) -> Pipeline:
    """Return a preprocessing + classifier pipeline for tabular dataset features."""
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
        raise ValueError(f"Unknown tabular model name: {model_name}")

    steps.append(("clf", clf))
    return Pipeline(steps)


def build_char_ngram_pipeline(config: dict, seed: int) -> Pipeline:
    """Build the Character n-gram TF-IDF + Calibrated Logistic Regression URL pipeline.

    Recommended primary architecture for raw URL strings:
    Raw URL -> Character n-gram TF-IDF -> Calibrated Logistic Regression.
    """
    url_cfg = config.get("url_model", {})
    ngram_range = tuple(url_cfg.get("ngram_range", [3, 5]))
    max_features = url_cfg.get("max_features", 20000)
    calib_method = url_cfg.get("calibration_method", "sigmoid")

    tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=3,
        sublinear_tf=True,
    )
    base_lr = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=seed,
    )
    calibrated_lr = CalibratedClassifierCV(
        estimator=base_lr,
        method=calib_method,
        cv=3,
    )
    return Pipeline([("tfidf", tfidf), ("clf", calibrated_lr)])


def build_word_ngram_pipeline(config: dict, seed: int) -> Pipeline:
    """Build Word/Token n-gram TF-IDF + Logistic Regression pipeline."""
    tfidf = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"[A-Za-z0-9]+",
        ngram_range=(1, 2),
        max_features=15000,
        min_df=3,
    )
    clf = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=seed,
    )
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def build_lexical_pipeline(config: dict, seed: int) -> Pipeline:
    """Build Enriched Lexical Features + Random Forest pipeline."""
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            n_jobs=-1,
            random_state=seed,
        )),
    ]
    return Pipeline(steps)


MODEL_NAMES = ["logistic_regression", "decision_tree", "random_forest"]

PRETTY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "char_ngram_lr": "Char n-gram + Calibrated LR",
    "word_ngram_lr": "Word/Token n-gram LR",
    "lexical_rf": "Lexical Random Forest",
}
