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


# ---- artifact loading --------------------------------------------------------
def test_artifacts_load(artifacts):
    assert "metadata" in artifacts
    meta = artifacts["metadata"]
    assert meta["random_seed"] == artifacts["config"]["split"]["random_seed"]
    assert len(meta["full_feature_columns"]) == 48
    assert len(meta["selected_features"]) == 10
    assert "url_model" in artifacts
    assert "metadata" in artifacts
    assert "external_validation" in meta


# ---- training/inference feature-order consistency ---------------------------
def test_url_model_feature_order_matches_training(artifacts):
    assert artifacts["metadata"]["url_model_features"] == FEATURE_ORDER


def test_reduced_features_subset_of_full(artifacts):
    meta = artifacts["metadata"]
    assert set(meta["selected_features"]) <= set(meta["full_feature_columns"])


# ---- URL prediction API & 3-level verdicts -----------------------------------
def test_predict_url_returns_valid_result(artifacts):
    result = predict_url("https://www.wikipedia.org", artifacts)
    assert result["predicted_class"] in ("phishing", "legitimate")
    assert 0.0 <= result["proba_phishing"] <= 1.0
    assert list(result["features"].keys()) == FEATURE_ORDER
    assert result["verdict_tier"] in ("likely_legitimate", "suspicious_uncertain", "likely_phishing")
    assert "confidence" in result
    assert "ood" in result
    assert "trusted_domain_signal" in result
    assert result["network_call_made"] is False


def test_predict_url_threshold_modes(artifacts):
    url = "https://www.wikipedia.org"
    res_bal = predict_url(url, artifacts, mode="balanced")
    res_low_fpr = predict_url(url, artifacts, mode="low_false_positive")
    res_high_rec = predict_url(url, artifacts, mode="high_recall")
    assert res_bal["thresholds"]["decision"] == 0.25
    assert res_low_fpr["thresholds"]["decision"] == 0.95
    assert res_high_rec["thresholds"]["decision"] == 0.05


def test_predict_url_ood_flagging(artifacts):
    # An extreme URL with huge length and unusual characters
    extreme_url = "http://unknown-domain-" + "a" * 500 + ".biz/path"
    res = predict_url(extreme_url, artifacts)
    assert res["ood"]["is_ood"] is True
    assert res["ood"]["warning"] is not None


# ---- Tabular prediction API --------------------------------------------------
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
