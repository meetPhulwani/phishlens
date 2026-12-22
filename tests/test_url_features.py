"""Tests: lexical and structural URL feature extraction and invalid-input handling."""

import pytest

from src.url_features import (
    FEATURE_ORDER,
    URLValidationError,
    extract_features,
    extract_registered_domain,
    extract_url_components,
    features_to_vector,
    validate_url,
)


def test_feature_values_for_known_url():
    f = extract_features("https://sub.example.com/a/b?x=1&y=2")
    assert f["url_length"] == len("https://sub.example.com/a/b?x=1&y=2")
    assert f["hostname_length"] == len("sub.example.com")
    assert f["num_dots"] == 2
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
    assert f["is_https"] == 0
    assert f["hostname_length"] == len("example.com")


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
    assert validate_url("example.com").startswith("http://")


def test_public_suffix_and_registered_domain():
    # Standard single-part TLD
    sub, reg, etld = extract_registered_domain("sub.example.com")
    assert sub == "sub"
    assert reg == "example.com"
    assert etld == "com"

    # Multi-part public suffix (.co.uk)
    sub, reg, etld = extract_registered_domain("shop.portal.store.co.uk")
    assert sub == "shop.portal"
    assert reg == "store.co.uk"
    assert etld == "co.uk"

    # Root domain without subdomain
    sub, reg, etld = extract_registered_domain("github.com")
    assert sub == ""
    assert reg == "github.com"
    assert etld == "com"

    # Structured component extraction
    comp = extract_url_components("https://sub.domain.co.uk/path/to/page?q=1#top")
    assert comp["registered_domain"] == "domain.co.uk"
    assert comp["subdomains"] == "sub"
    assert comp["path"] == "/path/to/page"
    assert comp["query"] == "q=1"
    assert comp["fragment"] == "top"


def test_punycode_and_homoglyphs():
    # Punycode
    f_puny = extract_features("http://xn--gogle-pra.com/signin")
    assert f_puny["has_punycode"] == 1.0

    # Cyrillic homoglyph
    f_homo = extract_features("http://аррӏе.com/verify")
    assert f_homo["has_homoglyphs"] == 1.0
    assert f_homo["has_unicode"] == 1.0


def test_port_and_fragment_and_redirect():
    f = extract_features("http://192.168.1.1:8080/bank/login?next=http://malicious.com#auth")
    assert f["has_port"] == 1.0
    assert f["is_non_standard_port"] == 1.0
    assert f["has_fragment"] == 1.0
    assert f["fragment_length"] == len("auth")
    assert f["has_redirect_keyword"] == 1.0
    assert f["num_path_separators"] == 2


def test_brand_mismatch_detection():
    # Legitimate google vs spoofed brand in subdomain or path
    f_legit = extract_features("https://www.google.com/search?q=test")
    assert f_legit["brand_domain_mismatch"] == 0.0

    f_spoof_sub = extract_features("http://google.com.account-update.xyz/login")
    assert f_spoof_sub["brand_domain_mismatch"] == 1.0

    f_spoof_path = extract_features("http://secure-login.info/paypal/verify.php")
    assert f_spoof_path["brand_domain_mismatch"] == 1.0


def test_percent_encoding_and_repeated_chars():
    f = extract_features("http://example.com/aaaaa/%20%20admin")
    assert f["max_repeated_chars"] >= 5
    assert f["num_percent_encoded"] == 2
    assert f["has_consecutive_encodings"] == 1.0
