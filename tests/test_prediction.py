"""Tests: artifact loading, prediction API, and train/inference consistency.

These tests require trained artifacts (`python -m src.train`); they are
skipped with a clear message if the artifacts are absent.
"""

import pandas as pd
import pytest

from src.data_loader import PROJECT_ROOT, load_config
from src.predict import load_artifacts, predict_feature_row, predict_url
from src.url_features import FEATURE_ORDER


@pytest.fixture(scope="module")
def artifacts():
    try:
        return load_artifacts()
    except FileNotFoundError:
        pytest.skip("Trained artifacts missing; run `python -m src.train`.")


# ---- 9. artifact loading ----------------------------------------------------
def test_artifacts_load(artifacts):
    assert "metadata" in artifacts
    meta = artifacts["metadata"]
    assert meta["random_seed"] == artifacts["config"]["split"]["random_seed"]
    assert len(meta["full_feature_columns"]) == 48
    assert len(meta["selected_features"]) == 10


# ---- 10. training/inference feature-order consistency -----------------------
def test_url_model_feature_order_matches_training(artifacts):
    assert artifacts["metadata"]["url_model_features"] == FEATURE_ORDER


def test_reduced_features_subset_of_full(artifacts):
    meta = artifacts["metadata"]
    assert set(meta["selected_features"]) <= set(meta["full_feature_columns"])


# ---- 5 & 8. prediction API --------------------------------------------------
def test_predict_url_returns_valid_result(artifacts):
    result = predict_url("https://www.wikipedia.org", artifacts)
    assert result["predicted_class"] in ("phishing", "legitimate")
    assert 0.0 <= result["proba_phishing"] <= 1.0
    assert list(result["features"].keys()) == FEATURE_ORDER


def test_common_sites_are_not_all_flagged(artifacts):
    """Bare well-known hostnames should not all come back as phishing."""
    wiki = predict_url("https://www.wikipedia.org", artifacts)
    assert wiki["predicted_class"] == "legitimate"
    google = predict_url("google.com", artifacts)
    assert google["predicted_class"] == "legitimate"
    phishing = predict_url(
        "http://secure-login-verify.paypa1-account.tk/webscr/update?id=1",
        artifacts,
    )
    assert phishing["predicted_class"] == "phishing"


def test_predict_feature_row_roundtrip(artifacts):
    """A real dataset row must predict through the tabular model."""
    config = load_config()
    csv = PROJECT_ROOT / config["dataset"]["csv_path"]
    if not csv.exists():
        pytest.skip("dataset CSV missing")
    row = pd.read_csv(csv, nrows=1)
    result = predict_feature_row(row, artifacts)
    assert result["predicted_class"] in ("phishing", "legitimate")
    assert result["n_features_used"] == 48
    reduced = predict_feature_row(row, artifacts, use_reduced=True)
    assert reduced["n_features_used"] == 10


def test_predict_feature_row_missing_columns_rejected(artifacts):
    bad = pd.DataFrame([{"URLLength": 30, "DomainLength": 12}])
    with pytest.raises(ValueError, match="missing"):
        predict_feature_row(bad, artifacts)


def test_predictions_do_not_fabricate_values(artifacts):
    """Extra unexpected columns are ignored, not merged into the features."""
    config = load_config()
    csv = PROJECT_ROOT / config["dataset"]["csv_path"]
    if not csv.exists():
        pytest.skip("dataset CSV missing")
    row = pd.read_csv(csv, nrows=1)
    row["totally_bogus_column"] = 999
    result = predict_feature_row(row, artifacts)
    assert result["n_features_used"] == 48
