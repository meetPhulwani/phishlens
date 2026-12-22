"""Lexical and structural feature extraction from raw URL strings.

These features use ONLY the URL string itself (no network access, no webpage
content, strictly offline). They power the URL-string models used by the
Streamlit URL-analysis page and evaluation pipelines.

Features include:
- Base lexical metrics (length, dots, hyphens, digits, ratio, entropy)
- Registered domain and effective TLD (eTLD+1) logic (Public Suffix List logic)
- Hostname label statistics (count, min/max/mean lengths)
- Look-alike characters, Unicode, homoglyphs, and punycode detection
- Repeated characters, subdomain entropy, and random-subdomain indicators
- URL percent-encoding indicators
- Port number detection (standard vs non-standard)
- Fragment and redirect-style indicators
- Brand/domain mismatch indicators
- Separate host, path, query, and fragment metrics
- Token-based features (delimited token counts vs simple substrings)
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import parse_qsl, unquote, urlparse

MAX_URL_LENGTH = 2048

# Suspicious keywords commonly abused in phishing
SUSPICIOUS_TOKENS = (
    "login", "verify", "secure", "account", "update", "confirm",
    "signin", "banking", "wallet", "password", "webscr", "auth",
    "security", "authenticate", "recovery", "checkpoint", "validation",
)

# Common targeted brands for mismatch detection
TARGETED_BRANDS = {
    "google": ["google.com", "google.co.uk", "google.ca", "google.de", "youtube.com", "gmail.com"],
    "microsoft": ["microsoft.com", "live.com", "office.com", "outlook.com", "azure.com", "office365.com", "onedrive.com"],
    "apple": ["apple.com", "icloud.com"],
    "amazon": ["amazon.com", "amazon.co.uk", "amazon.de", "amazon.co.jp", "aws.amazon.com"],
    "paypal": ["paypal.com", "paypal.me"],
    "netflix": ["netflix.com"],
    "facebook": ["facebook.com", "fb.com", "meta.com"],
    "github": ["github.com", "github.io"],
    "chase": ["chase.com"],
    "wellsfargo": ["wellsfargo.com"],
    "bankofamerica": ["bankofamerica.com", "bofa.com"],
    "citi": ["citi.com", "citibank.com"],
    "openai": ["openai.com", "chatgpt.com"],
    "dropbox": ["dropbox.com"],
    "instagram": ["instagram.com"],
    "twitter": ["twitter.com", "x.com"],
    "whatsapp": ["whatsapp.com"],
    "linkedin": ["linkedin.com"],
    "steam": ["steampowered.com", "steamcommunity.com"],
    "coinbase": ["coinbase.com"],
    "binance": ["binance.com"],
    "dhl": ["dhl.com", "dhl.de"],
    "usps": ["usps.com"],
}

# TLDs frequently associated with low-cost / abusive registration campaigns
SUSPICIOUS_TLDS = {
    "top", "xyz", "club", "work", "icu", "buzz", "cam", "bid", "link",
    "info", "tk", "ml", "ga", "cf", "gq", "loan", "men", "date", "stream",
    "trade", "party", "click", "racing", "review", "accountant", "download",
    "science", "gdn", "vip", "win", "online", "network",
}

# Standard common reputable generic or national TLDs
COMMON_TLDS = {
    "com", "org", "net", "edu", "gov", "mil", "io", "dev", "app",
    "de", "uk", "ca", "au", "fr", "jp", "cn", "in", "it", "nl", "eu",
}

# Common multi-part public suffixes (eTLDs)
MULTI_PART_PUBLIC_SUFFIXES = {
    # UK
    "co.uk", "org.uk", "gov.uk", "ac.uk", "me.uk", "net.uk", "ltd.uk", "plc.uk",
    # Australia
    "com.au", "net.au", "org.au", "edu.au", "gov.au", "asn.au", "id.au",
    # New Zealand
    "co.nz", "net.nz", "org.nz", "govt.nz", "ac.nz", "geek.nz",
    # India
    "co.in", "net.in", "org.in", "gen.in", "firm.in", "ind.in", "ac.in", "edu.in", "res.in", "gov.in",
    # Japan
    "co.jp", "ne.jp", "ac.jp", "go.jp", "or.jp", "ed.jp", "gr.jp", "ad.jp",
    # South Africa
    "co.za", "org.za", "web.za", "gov.za", "ac.za", "net.za",
    # Brazil
    "com.br", "net.br", "org.br", "gov.br", "edu.br", "adv.br", "mil.br",
    # China
    "com.cn", "net.cn", "gov.cn", "org.cn", "edu.cn", "ac.cn",
    # Singapore
    "com.sg", "edu.sg", "gov.sg", "net.sg", "org.sg",
    # Hong Kong
    "com.hk", "edu.hk", "gov.hk", "net.hk", "org.hk",
    # Mexico
    "com.mx", "org.mx", "gob.mx", "edu.mx", "net.mx",
    # South Korea
    "co.kr", "ne.kr", "re.kr", "go.kr", "or.kr", "ac.kr", "pe.kr",
    # Turkey
    "com.tr", "org.tr", "edu.tr", "gov.tr", "net.tr", "gen.tr",
    # Russia
    "com.ru", "net.ru", "org.ru", "pp.ru",
    # Canada
    "gc.ca",
    # Israel
    "co.il", "org.il", "gov.il", "ac.il", "net.il",
    # Taiwan
    "com.tw", "org.tw", "gov.tw", "edu.tw", "net.tw",
    # Malaysia
    "com.my", "net.my", "org.my", "gov.my", "edu.my",
    # Indonesia
    "co.id", "net.id", "org.id", "go.id", "ac.id", "web.id",
    # Others / Hosted
    "co.vu", "github.io", "gitlab.io", "web.app", "firebaseapp.com",
}

# Cyrillic and other lookalike characters commonly substituted for Latin
HOMOGLYPH_CHARS = {
    '\u0430': 'a', '\u0435': 'e', '\u043e': 'o', '\u0440': 'p', '\u0441': 'c',
    '\u0443': 'y', '\u0445': 'x', '\u0456': 'i', '\u0458': 'j', '\u0455': 's',
    '\u0410': 'A', '\u0412': 'B', '\u0415': 'E', '\u041a': 'K', '\u041c': 'M',
    '\u041d': 'H', '\u041e': 'O', '\u0420': 'P', '\u0421': 'C', '\u0422': 'T',
    '\u0425': 'X', '\u03bf': 'o', '\u03c1': 'p', '\u03c5': 'u', '\u03bd': 'v',
}

FEATURE_ORDER = [
    # 15 original base features (preserved for backward compatibility)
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
    # New structural and PSL-aware features
    "tld_length",
    "is_common_tld",
    "is_suspicious_tld",
    "num_hostname_labels",
    "min_label_length",
    "max_label_length",
    "mean_label_length",
    "has_punycode",
    "has_unicode",
    "has_homoglyphs",
    "max_repeated_chars",
    "subdomain_entropy",
    "subdomain_digit_ratio",
    "has_hex_or_random_subdomain",
    "num_percent_encoded",
    "has_consecutive_encodings",
    "has_port",
    "is_non_standard_port",
    "has_fragment",
    "fragment_length",
    "has_redirect_keyword",
    "brand_domain_mismatch",
    "path_length",
    "query_length",
    "path_token_count",
    "num_suspicious_tokens",
    "token_count",
]


class URLValidationError(ValueError):
    """Raised when the input is not a URL we can analyze."""


def validate_url(url: str, max_length: int | None = MAX_URL_LENGTH) -> str:
    """Validate and normalize a URL string.

    Returns the normalized URL (scheme added if missing) or raises
    URLValidationError with a user-readable message.
    """
    if not isinstance(url, str):
        raise URLValidationError("URL must be a string.")
    url = url.strip()
    if not url:
        raise URLValidationError("URL is empty.")
    if max_length is not None and len(url) > max_length:
        raise URLValidationError(f"URL exceeds the {max_length}-character limit.")
    if any(ch.isspace() for ch in url):
        raise URLValidationError("URL must not contain whitespace.")
    if "://" not in url:
        url = "http://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise URLValidationError("Only http and https URLs are supported.")
    if not parsed.hostname:
        raise URLValidationError("URL has no recognizable hostname.")
    if "." not in parsed.hostname and not _is_ip(parsed.hostname):
        raise URLValidationError("Hostname looks incomplete (no dot and not an IP).")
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


def extract_registered_domain(hostname: str) -> tuple[str, str, str]:
    """Extract (subdomains, registered_domain, effective_tld) from hostname.

    Uses Public Suffix List rules for multi-part TLDs and standard TLDs.
    Returns:
        (subdomains, registered_domain, effective_tld)
    """
    if not hostname:
        return "", "", ""

    hostname = hostname.lower().strip(".")
    if _is_ip(hostname):
        return "", hostname, ""

    labels = hostname.split(".")
    if len(labels) <= 1:
        return "", hostname, ""

    # Check two-part public suffix first (e.g., "co.uk")
    if len(labels) >= 2:
        two_part = f"{labels[-2]}.{labels[-1]}"
        if two_part in MULTI_PART_PUBLIC_SUFFIXES:
            effective_tld = two_part
            if len(labels) >= 3:
                registered_domain = f"{labels[-3]}.{two_part}"
                subdomains = ".".join(labels[:-3])
            else:
                registered_domain = two_part
                subdomains = ""
            return subdomains, registered_domain, effective_tld

    # Fallback to single-label TLD (e.g., "com", "org")
    effective_tld = labels[-1]
    registered_domain = f"{labels[-2]}.{labels[-1]}"
    subdomains = ".".join(labels[:-2])
    return subdomains, registered_domain, effective_tld


def _check_brand_mismatch(url: str, registered_domain: str, subdomains: str, path_and_query: str) -> float:
    """Detect if a targeted high-profile brand appears in subdomains/path while registered domain differs."""
    reg_clean = registered_domain.lower()
    lower_subs = subdomains.lower()
    lower_pq = path_and_query.lower()

    for brand, legit_domains in TARGETED_BRANDS.items():
        is_legit_domain = any(reg_clean == ld or reg_clean.endswith("." + ld) for ld in legit_domains)
        if is_legit_domain:
            continue

        # If brand name is in subdomains or path/query as a distinct token or keyword
        brand_in_sub = brand in lower_subs
        brand_in_pq = (
            f"/{brand}" in lower_pq or
            f"={brand}" in lower_pq or
            f"-{brand}" in lower_pq or
            f"{brand}-" in lower_pq or
            f"_{brand}" in lower_pq or
            f".{brand}" in lower_pq
        )
        # Also check if brand appears in registered domain label if it's an impersonating domain (e.g. login-apple-verify.com)
        brand_in_reg = brand in reg_clean and not any(reg_clean == ld for ld in legit_domains)

        if brand_in_sub or brand_in_pq or brand_in_reg:
            return 1.0

    return 0.0


def extract_features(url: str, max_length: int | None = MAX_URL_LENGTH) -> dict[str, float]:
    """Extract lexical and structural feature dictionary from a URL string."""
    url = validate_url(url, max_length=max_length)
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    lower_url = url.lower()
    raw_path = parsed.path or ""
    raw_query = parsed.query or ""
    raw_fragment = parsed.fragment or ""

    labels = hostname.split(".") if hostname else []
    is_ip = _is_ip(hostname)

    subdomains, reg_domain, etld = extract_registered_domain(hostname)

    # Subdomains count (ignoring leading www for domain counting)
    sub_labels = [s for s in subdomains.split(".") if s]
    num_subdomains = float(len(sub_labels))

    # Base counts
    num_digits = sum(ch.isdigit() for ch in url)
    special = re.sub(r"[A-Za-z0-9./:\-]", "", url)

    # Label statistics
    label_lens = [len(lbl) for lbl in labels] if labels else [0]
    min_label_len = float(min(label_lens))
    max_label_len = float(max(label_lens))
    mean_label_len = float(sum(label_lens) / len(label_lens)) if label_lens else 0.0

    # Suspicious lookalikes / Unicode / Homoglyphs / Punycode
    has_punycode = float("xn--" in hostname or "xn--" in lower_url)
    has_unicode = float(any(ord(c) > 127 for c in url))
    has_homoglyphs = float(any(ch in HOMOGLYPH_CHARS for ch in url))

    # Repeated characters
    max_repeat = 1
    current_repeat = 1
    for i in range(1, len(url)):
        if url[i] == url[i - 1]:
            current_repeat += 1
            if current_repeat > max_repeat:
                max_repeat = current_repeat
        else:
            current_repeat = 1

    # Subdomain statistics
    sub_entropy = _entropy(subdomains) if subdomains else 0.0
    sub_digits = sum(ch.isdigit() for ch in subdomains) if subdomains else 0
    sub_digit_ratio = (sub_digits / len(subdomains)) if subdomains else 0.0
    # Check if any subdomain label looks random/hex (e.g. hex length >= 8, or high entropy > 3.5 with length > 8)
    has_hex = False
    if subdomains:
        for lbl in sub_labels:
            if len(lbl) >= 8 and (all(c in "0123456789abcdef" for c in lbl) or _entropy(lbl) > 3.5):
                has_hex = True
                break
    has_hex_or_random_sub = float(has_hex)

    # URL encodings
    num_percent = float(url.count("%"))
    has_consecutive_enc = float(bool(re.search(r"%[0-9a-fA-F]{2}%[0-9a-fA-F]{2}", url)))

    # Port detection
    has_port = float(parsed.port is not None)
    is_non_standard = float(parsed.port not in (None, 80, 443))

    # Fragment and redirect indicators
    has_fragment = float(bool(raw_fragment or "#" in url))
    fragment_len = float(len(raw_fragment))
    redirect_pattern = r"(?:url|redirect|return|next|dest|target|r)=|//.*//"
    has_redirect = float(bool(re.search(redirect_pattern, lower_url)) or ("//" in raw_path))

    # Brand mismatch
    brand_mismatch = _check_brand_mismatch(url, reg_domain, subdomains, raw_path + "?" + raw_query)

    # Delimited tokens
    tokens = [t for t in re.split(r"[./:\-_?=&%#]+", lower_url) if t]
    num_suspicious_tokens = float(sum(1 for t in tokens if t in SUSPICIOUS_TOKENS))
    token_count = float(len(tokens))

    # TLD metrics
    etld_clean = etld.lower().strip(".")
    tld_length = float(len(etld_clean))
    is_common_tld = float(etld_clean in COMMON_TLDS)
    is_suspicious_tld = float(etld_clean in SUSPICIOUS_TLDS)

    return {
        # Base 15 features
        "url_length": float(len(url)),
        "hostname_length": float(len(hostname)),
        "num_dots": float(url.count(".")),
        "num_hyphens": float(url.count("-")),
        "num_digits": float(num_digits),
        "digit_ratio": num_digits / len(url),
        "num_subdomains": num_subdomains,
        "is_ip_host": float(is_ip),
        "has_at_symbol": float("@" in url),
        "num_path_separators": float(raw_path.count("/")),
        "num_query_params": float(len(parse_qsl(raw_query, keep_blank_values=True))),
        "is_https": float(parsed.scheme == "https"),
        "num_special_chars": float(len(special)),
        "has_suspicious_token": float(any(t in lower_url for t in SUSPICIOUS_TOKENS)),
        "hostname_entropy": _entropy(hostname),
        # New features
        "tld_length": tld_length,
        "is_common_tld": is_common_tld,
        "is_suspicious_tld": is_suspicious_tld,
        "num_hostname_labels": float(len(labels)),
        "min_label_length": min_label_len,
        "max_label_length": max_label_len,
        "mean_label_length": mean_label_len,
        "has_punycode": has_punycode,
        "has_unicode": has_unicode,
        "has_homoglyphs": has_homoglyphs,
        "max_repeated_chars": float(max_repeat),
        "subdomain_entropy": sub_entropy,
        "subdomain_digit_ratio": sub_digit_ratio,
        "has_hex_or_random_subdomain": has_hex_or_random_sub,
        "num_percent_encoded": num_percent,
        "has_consecutive_encodings": has_consecutive_enc,
        "has_port": has_port,
        "is_non_standard_port": is_non_standard,
        "has_fragment": has_fragment,
        "fragment_length": fragment_len,
        "has_redirect_keyword": has_redirect,
        "brand_domain_mismatch": brand_mismatch,
        "path_length": float(len(raw_path)),
        "query_length": float(len(raw_query)),
        "path_token_count": float(len([p for p in re.split(r"[/_.\-]+", raw_path) if p])),
        "num_suspicious_tokens": num_suspicious_tokens,
        "token_count": token_count,
    }


def extract_url_components(url: str) -> dict[str, str]:
    """Parse a validated URL into structured component strings."""
    url = validate_url(url)
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    subdomains, reg_domain, etld = extract_registered_domain(hostname)
    return {
        "raw_url": url,
        "scheme": parsed.scheme,
        "hostname": hostname,
        "subdomains": subdomains,
        "registered_domain": reg_domain,
        "effective_tld": etld,
        "path": parsed.path or "/",
        "query": parsed.query or "",
        "fragment": parsed.fragment or "",
        "port": str(parsed.port) if parsed.port else "",
    }


def features_to_vector(features: dict[str, float]) -> list[float]:
    """Order a feature dict into the canonical training-time column order."""
    return [features[name] for name in FEATURE_ORDER]
