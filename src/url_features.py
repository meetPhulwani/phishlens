"""Lexical feature extraction from raw URL strings.

These features use ONLY the URL string itself (no network access, no webpage
content). They power the separate "URL-string model" used by the Streamlit
URL-analysis page. They deliberately do NOT pretend to supply webpage-derived
information (line counts, favicons, external references, ...) that the main
tabular models use.

Feature definitions
-------------------
url_length            total characters in the URL
hostname_length       characters in the hostname
num_dots              '.' characters in the hostname after ignoring a
                      leading 'www.' (so example.com and www.example.com match)
num_hyphens           '-' characters in the full URL
num_digits            digit characters in the full URL
digit_ratio           num_digits / url_length
num_subdomains        extra hostname labels beyond domain + TLD
                      (a leading 'www.' is ignored; it is not an extra subdomain)
is_ip_host            1 if the hostname is an IPv4/IPv6 address
has_at_symbol         1 if '@' appears in the URL
num_path_separators   '/' characters in the path component
num_query_params      number of key=value pairs in the query string
is_https              1 if the scheme is https
num_special_chars     characters that are not alphanumeric and not in './:-'
has_suspicious_token  1 if the URL contains a token commonly abused in
                      phishing (login, verify, secure, account, update,
                      confirm, signin, banking, wallet, password, webscr)
hostname_entropy      Shannon entropy of the hostname characters (bits/char);
                      random-looking algorithmically generated hosts score high
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import parse_qsl, urlparse

MAX_URL_LENGTH = 2048

SUSPICIOUS_TOKENS = (
    "login", "verify", "secure", "account", "update", "confirm",
    "signin", "banking", "wallet", "password", "webscr",
)

FEATURE_ORDER = [
    "url_length",
    "hostname_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "digit_ratio",
    "num_subdomains",
    "is_ip_host",
    "has_at_symbol",
    "num_path_separators",
    "num_query_params",
    "is_https",
    "num_special_chars",
    "has_suspicious_token",
    "hostname_entropy",
]


class URLValidationError(ValueError):
    """Raised when the input is not a URL we can analyze."""


def validate_url(url: str, max_length: int | None = MAX_URL_LENGTH) -> str:
    """Validate and normalize a URL string.

    Returns the normalized URL (scheme added if missing) or raises
    URLValidationError with a user-readable message. ``max_length`` guards
    interactive input; pass None for trusted batch extraction (the dataset
    contains a few URLs longer than the interactive cap).

    A missing scheme defaults to https, matching how modern browsers treat a
    typed hostname. Wrapping quotes and angle brackets from copy-paste are
    stripped.
    """
    if not isinstance(url, str):
        raise URLValidationError("URL must be a string.")
    url = url.strip().strip("<>").strip().strip("\"'")
    if not url:
        raise URLValidationError("URL is empty.")
    if max_length is not None and len(url) > max_length:
        raise URLValidationError(f"URL exceeds the {max_length}-character limit.")
    if any(ch.isspace() for ch in url):
        raise URLValidationError("URL must not contain whitespace.")
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise URLValidationError("Only http and https URLs are supported.")
    if not parsed.hostname:
        raise URLValidationError("URL has no recognizable hostname.")
    if "." not in parsed.hostname and not _is_ip(parsed.hostname):
        raise URLValidationError("Hostname looks incomplete (no dot and not an IP).")
    # Browsers often add a trailing slash to a bare host. That extra character
    # is an empty path, not a real directory, but it changed url_length enough
    # to flip the lexical model from legitimate to phishing.
    if parsed.path == "/":
        url = parsed._replace(path="").geturl()
    return url


def _is_ip(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_features(url: str, max_length: int | None = MAX_URL_LENGTH) -> dict[str, float]:
    """Extract the lexical feature dict from a validated URL string."""
    url = validate_url(url, max_length=max_length)
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    lower = url.lower()

    labels = [p for p in hostname.split(".") if p] if hostname else []
    is_ip = _is_ip(hostname)
    # A leading "www." is the default public hostname, not an extra subdomain.
    # Treating it as one made ordinary sites (google.com vs www.google.com)
    # look unlike the dataset's legitimate homepages.
    if labels and labels[0].lower() == "www":
        labels = labels[1:]
    num_subdomains = 0 if is_ip else max(len(labels) - 2, 0)

    num_digits = sum(ch.isdigit() for ch in url)
    special = re.sub(r"[A-Za-z0-9./:\-]", "", url)
    # A lone trailing slash is an empty path, not a real directory.
    path_seps = 0 if parsed.path in ("", "/") else parsed.path.count("/")

    return {
        "url_length": float(len(url)),
        "hostname_length": float(len(hostname)),
        "num_dots": float(".".join(labels).count(".") if labels else 0),
        "num_hyphens": float(url.count("-")),
        "num_digits": float(num_digits),
        "digit_ratio": num_digits / len(url),
        "num_subdomains": float(num_subdomains),
        "is_ip_host": float(is_ip),
        "has_at_symbol": float("@" in url),
        "num_path_separators": float(path_seps),
        "num_query_params": float(len(parse_qsl(parsed.query, keep_blank_values=True))),
        "is_https": float(parsed.scheme == "https"),
        "num_special_chars": float(len(special)),
        "has_suspicious_token": float(any(t in lower for t in SUSPICIOUS_TOKENS)),
        "hostname_entropy": _entropy(hostname),
    }


def features_to_vector(features: dict[str, float]) -> list[float]:
    """Order a feature dict into the canonical training-time column order."""
    return [features[name] for name in FEATURE_ORDER]
