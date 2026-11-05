"""Tests: lexical URL feature extraction and invalid-input handling."""

import pytest

from src.url_features import (
    FEATURE_ORDER,
    URLValidationError,
    extract_features,
    features_to_vector,
    validate_url,
)


def test_feature_values_for_known_url():
    f = extract_features("https://sub.example.com/a/b?x=1&y=2")
    assert f["url_length"] == len("https://sub.example.com/a/b?x=1&y=2")
    assert f["hostname_length"] == len("sub.example.com")
    assert f["num_dots"] == 2  # hostname dots after ignoring www
    assert f["num_subdomains"] == 1
    assert f["is_https"] == 1
    assert f["num_query_params"] == 2
    assert f["num_path_separators"] == 2
    assert f["is_ip_host"] == 0
    assert f["has_at_symbol"] == 0


def test_ip_host_and_suspicious_token():
    f = extract_features("http://192.168.10.1/login")
    assert f["is_ip_host"] == 1
    assert f["num_subdomains"] == 0
    assert f["has_suspicious_token"] == 1
    assert f["is_https"] == 0


def test_scheme_added_when_missing():
    f = extract_features("example.com")
    assert f["is_https"] == 1
    assert f["hostname_length"] == len("example.com")


def test_www_is_not_counted_as_subdomain():
    www = extract_features("https://www.example.com")
    apex = extract_features("https://example.com")
    assert www["num_subdomains"] == 0
    assert apex["num_subdomains"] == 0
    assert www["num_dots"] == apex["num_dots"] == 1
    assert extract_features("https://login.example.com")["num_subdomains"] == 1


def test_trailing_slash_is_empty_path():
    slash = extract_features("https://example.com/")
    bare = extract_features("https://example.com")
    assert slash["num_path_separators"] == 0
    assert slash["url_length"] == bare["url_length"]
    assert extract_features("https://example.com/a/b")["num_path_separators"] == 2


def test_feature_order_and_vector():
    f = extract_features("https://example.com")
    assert list(f.keys()) == FEATURE_ORDER
    vec = features_to_vector(f)
    assert len(vec) == len(FEATURE_ORDER)
    assert vec[0] == f["url_length"]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "ftp://example.com",
        "http://",
        "no spaces allowed.com/ path",
        "justaword",
        "x" * 3000,
    ],
)
def test_invalid_inputs_rejected(bad):
    with pytest.raises(URLValidationError):
        extract_features(bad)


def test_long_url_allowed_when_cap_disabled():
    url = "http://example.com/" + "a" * 3000
    with pytest.raises(URLValidationError):
        extract_features(url)  # interactive cap applies
    f = extract_features(url, max_length=None)  # batch mode
    assert f["url_length"] > 3000


def test_validate_url_normalizes():
    assert validate_url("example.com").startswith("https://")
    assert validate_url("<https://example.com>").startswith("https://")
