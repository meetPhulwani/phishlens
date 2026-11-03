"""Tests: dataset loading, schema checks, labels, leakage prevention,
missing-value handling, training, and metric generation."""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    PROJECT_ROOT,
    get_feature_columns,
    load_config,
    load_raw_dataset,
    make_target,
    split_dataset,
)
from src.evaluate import evaluate_model, time_inference
from src.feature_selection import select_features
from src.preprocessing import MODEL_NAMES, build_model_pipeline


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def dataset(config):
    csv = PROJECT_ROOT / config["dataset"]["csv_path"]
    if not csv.exists():
        pytest.skip("PhiUSIIL CSV not present; see data/README.md")
    return load_raw_dataset(config)


@pytest.fixture(scope="module")
def synthetic():
    """Small synthetic frame mimicking the schema for fast model tests."""
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(
        {
            "f_count": rng.integers(0, 50, n).astype(float),
            "f_ratio": rng.random(n),
            "f_flag": rng.integers(0, 2, n).astype(float),
            "f_len": rng.integers(5, 200, n).astype(float),
        }
    )
    # label depends on features so models can learn something
    y = ((X.f_count + 40 * X.f_ratio + 10 * X.f_flag) > 45).astype(int)
    return X, pd.Series(y, name="is_phishing")


# ---- 1. dataset loading and schema -----------------------------------------
def test_dataset_schema(dataset, config):
    assert len(dataset) > 200_000
    assert config["dataset"]["target_column"] in dataset.columns
    feature_cols = get_feature_columns(dataset, config)
    assert len(feature_cols) == 48
    # every eligible feature is numeric
    for col in feature_cols:
        assert pd.api.types.is_numeric_dtype(dataset[col])


def test_no_duplicate_urls(dataset):
    assert dataset["URL"].duplicated().sum() == 0


# ---- 3. label validation ----------------------------------------------------
def test_label_mapping(dataset, config):
    y = make_target(dataset, config)
    assert set(y.unique()) == {0, 1}
    # raw label 0 (phishing) must map to positive class 1
    raw = dataset[config["dataset"]["target_column"]]
    assert ((raw == 0) == (y == 1)).all()


# ---- 4. leakage prevention --------------------------------------------------
def test_leaky_and_identifier_columns_excluded(dataset, config):
    feature_cols = get_feature_columns(dataset, config)
    for banned in ("URLSimilarityIndex", "TLDLegitimateProb", "URL",
                   "FILENAME", "Domain", "TLD", "Title", "label"):
        assert banned not in feature_cols


def test_feature_selection_uses_training_data_only(synthetic, config):
    X, y = synthetic
    X_train, y_train = X.iloc[:300], y.iloc[:300]
    selected, importances = select_features(X_train, y_train, config)
    assert 0 < len(selected) <= config["feature_selection"]["top_k"]
    assert set(selected) <= set(X.columns)
    assert len(importances) == X.shape[1]


def test_split_is_stratified_and_seeded(dataset, config):
    df_train, df_test, y_train, y_test = split_dataset(dataset, config)
    assert len(df_test) == pytest.approx(
        len(dataset) * config["split"]["test_size"], rel=0.01
    )
    # class proportions preserved within 1 percentage point
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    # same seed -> same split
    df_train2, _, _, _ = split_dataset(dataset, config)
    assert df_train.index.equals(df_train2.index)


# ---- 2 & 5. missing values + model training --------------------------------
@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_pipeline_trains_and_handles_missing_values(model_name, synthetic, config):
    X, y = synthetic
    pipe = build_model_pipeline(model_name, config, seed=42)
    pipe.fit(X, y)
    X_missing = X.head(10).copy()
    X_missing.iloc[0, 0] = np.nan  # imputer must handle this at inference
    preds = pipe.predict(X_missing)
    assert set(preds) <= {0, 1}
    assert pipe.score(X, y) > 0.9


# ---- 6. metric generation ---------------------------------------------------
def test_metric_generation(synthetic, config):
    X, y = synthetic
    pipe = build_model_pipeline("random_forest", config, seed=42)
    pipe.fit(X.iloc[:300], y.iloc[:300])
    metrics = evaluate_model(pipe, X.iloc[300:], y.iloc[300:])
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= metrics[key] <= 1.0
    cm = np.array(metrics["confusion_matrix"])
    assert cm.shape == (2, 2)
    assert cm.sum() == 100  # all 100 test rows accounted for
    timing = time_inference(pipe, X.iloc[300:], config)
    assert timing["ms_per_batch"] > 0
