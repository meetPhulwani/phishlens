"""Regression tests for reported failure modes and genuine legitimate domains."""

import pytest

from src.data_loader import load_external_validation_dataset
from src.predict import load_artifacts, predict_url
from src.url_features import extract_features, extract_url_components, validate_url


@pytest.fixture(scope="module")
def artifacts():
    return load_artifacts()


# -----------------------------------------------------------------------------
# 1. Reported genuine legitimate domain failures
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "https://github.com",
        "https://www.github.com",
        "https://www.google.com",
        "https://www.google.com/",
        "https://openai.com",
        "https://example.com",
        "https://stackoverflow.com",
    ],
)
def test_reported_legitimate_domains_classified_legitimate(artifacts, url):
    """Reported failures: genuine root/popular domains must be classified as likely legitimate."""
    res = predict_url(url, artifacts)
    assert res["verdict_tier"] == "likely_legitimate", (
        f"{url} was classified as {res['verdict_tier']} with proba {res['proba_phishing']:.4f}"
    )
    assert res["predicted_class"] == "legitimate"
    assert res["proba_phishing"] < 0.30


# -----------------------------------------------------------------------------
# 2. Legitimate URLs with paths, queries, and fragments
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/torvalds/linux/blob/master/README.md",
        "https://www.google.com/search?q=machine+learning",
        "https://en.wikipedia.org/wiki/Phishing",
        "https://docs.python.org/3/library/urllib.parse.html",
        "https://pypi.org/project/scikit-learn/#history",
    ],
)
def test_legitimate_urls_with_paths_and_queries(artifacts, url):
    """Legitimate URLs with deep paths, query strings, and fragments must not be flagged phishing."""
    res = predict_url(url, artifacts)
    assert res["verdict_tier"] == "likely_legitimate"
    assert res["predicted_class"] == "legitimate"


# -----------------------------------------------------------------------------
# 3. Phishing-like URLs with and without www
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "http://login-apple-verify.com",
        "http://www.login-apple-verify.com",
        "http://secure-login-wellsfargo.com",
    ],
)
def test_phishing_with_and_without_www(artifacts, url):
    """Phishing URLs must be flagged regardless of www prefix presence."""
    res = predict_url(url, artifacts)
    assert res["verdict_tier"] == "likely_phishing"
    assert res["predicted_class"] == "phishing"
    assert res["proba_phishing"] >= 0.70


# -----------------------------------------------------------------------------
# 4. Unicode and Punycode URLs
# -----------------------------------------------------------------------------
def test_punycode_and_homoglyph_detection(artifacts):
    puny_url = "http://xn--gogle-pra.com"
    res_puny = predict_url(puny_url, artifacts)
    assert res_puny["features"]["has_punycode"] == 1.0
    assert res_puny["verdict_tier"] in ("likely_phishing", "suspicious_uncertain")

    homo_url = "http://аррӏе.com"
    res_homo = predict_url(homo_url, artifacts)
    assert res_homo["features"]["has_homoglyphs"] == 1.0
    assert res_homo["features"]["has_unicode"] == 1.0


# -----------------------------------------------------------------------------
# 5. URLs with ports, fragments, encoded chars, and subdomains
# -----------------------------------------------------------------------------
def test_ports_fragments_encoded_subdomains(artifacts):
    url_port = "http://10.0.0.1:8080/bank#login"
    res_port = predict_url(url_port, artifacts)
    assert res_port["features"]["has_port"] == 1.0
    assert res_port["features"]["is_non_standard_port"] == 1.0
    assert res_port["features"]["has_fragment"] == 1.0
    assert res_port["verdict_tier"] == "likely_phishing"

    url_redirect = "http://sub.domain.com/%20admin/login?next=//malicious.com"
    res_red = predict_url(url_redirect, artifacts)
    assert res_red["features"]["num_percent_encoded"] >= 1
    assert res_red["features"]["has_redirect_keyword"] == 1.0
    assert res_red["verdict_tier"] == "likely_phishing"


# -----------------------------------------------------------------------------
# 6. External validation dataset regression check
# -----------------------------------------------------------------------------
def test_external_validation_dataset_performance(artifacts):
    """Evaluate against the external benchmark dataset."""
    df_ext = load_external_validation_dataset()
    correct = 0
    total = len(df_ext)

    for _, row in df_ext.iterrows():
        res = predict_url(row["url"], artifacts)
        expected = int(row["is_phishing"])
        pred_binary = 1 if res["predicted_class"] == "phishing" else 0
        if pred_binary == expected:
            correct += 1

    accuracy = correct / total
    # Acceptance: external benchmark accuracy must be robustly higher than random baseline
    assert accuracy >= 0.85, f"External accuracy {accuracy:.2%} is below 85% requirement"

