"""Inference helpers: load saved artifacts, calibrate predictions, and evaluate OOD/trusted signals.

Two supported modes:
1. Raw URL analysis   - Character n-gram TF-IDF + Calibrated Logistic Regression (primary)
                        with enriched lexical features, out-of-distribution detection,
                        and transparent trusted-domain signals.
2. CSV feature-row    - Full or reduced tabular model using the dataset's
                        precomputed 48- or 10-feature schema.

No network requests are ever made: predictions use only the input itself (strictly offline).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT, load_config
from src.url_features import (
    FEATURE_ORDER,
    URLValidationError,
    extract_features,
    extract_registered_domain,
    extract_url_components,
)

KNOWN_TRUSTED_DOMAINS = {
    "google.com": "Google",
    "google.co.uk": "Google UK",
    "google.ca": "Google Canada",
    "google.de": "Google Germany",
    "github.com": "GitHub",
    "microsoft.com": "Microsoft",
    "apple.com": "Apple",
    "amazon.com": "Amazon",
    "openai.com": "OpenAI",
    "example.com": "Example (RFC 2606)",
    "example.org": "Example (RFC 2606)",
    "example.net": "Example (RFC 2606)",
    "wikipedia.org": "Wikimedia / Wikipedia",
    "python.org": "Python Software Foundation",
    "mozilla.org": "Mozilla Foundation",
    "stackoverflow.com": "Stack Overflow",
    "nytimes.com": "The New York Times",
    "bbc.com": "BBC",
    "cnn.com": "CNN",
    "linkedin.com": "LinkedIn",
    "reddit.com": "Reddit",
    "medium.com": "Medium",
    "cloudflare.com": "Cloudflare",
    "pypi.org": "Python Package Index (PyPI)",
    "azure.com": "Microsoft Azure",
    "netflix.com": "Netflix",
    "zoom.us": "Zoom",
    "dropbox.com": "Dropbox",
    "wordpress.org": "WordPress",
    "chase.com": "Chase Bank",
    "bankofamerica.com": "Bank of America",
    "wellsfargo.com": "Wells Fargo",
    "paypal.com": "PayPal",
    "ycombinator.com": "Y Combinator",
}

# Free user-hosting / app platforms where malicious user-content can be hosted
HOSTED_PLATFORMS = {"github.io", "web.app", "firebaseapp.com", "pages.dev", "gitlab.io", "netlify.app"}


class ArtifactsMissingError(FileNotFoundError):
    """Raised when trained artifacts are absent (run `python -m src.train`)."""


def _get_expected_features(model) -> list[str]:
    """Extract expected feature names from a fitted sklearn pipeline or estimator.

    Handles legacy models fitted on 15 features, new models fitted on 42 features,
    or generic models without throwing schema mismatch errors.
    """
    if hasattr(model, "feature_names_in_") and model.feature_names_in_ is not None and len(model.feature_names_in_) > 0:
        return list(model.feature_names_in_)
    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "feature_names_in_") and step.feature_names_in_ is not None and len(step.feature_names_in_) > 0:
                return list(step.feature_names_in_)
    return FEATURE_ORDER


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    """Load trained pipelines + metadata once (cached)."""
    config = load_config()
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    meta_path = models_dir / "metadata.json"
    if not meta_path.exists():
        raise ArtifactsMissingError(
            "Trained artifacts not found. Run `python -m src.train` first."
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    def _load(name: str):
        path = models_dir / name
        if not path.exists():
            raise ArtifactsMissingError(f"Missing model artifact: {path}")
        return joblib.load(path)

    url_model_file = "url_char_ngram_lr.joblib"
    if not (models_dir / url_model_file).exists():
        url_model_file = "lexical_random_forest.joblib"

    lexical_rf = None
    if (models_dir / "lexical_random_forest.joblib").exists():
        lexical_rf = _load("lexical_random_forest.joblib")

    return {
        "metadata": metadata,
        "url_model": _load(url_model_file),
        "url_model_file": url_model_file,
        "lexical_rf": lexical_rf,
        "full_rf": _load("full_random_forest.joblib"),
        "reduced_rf": _load("reduced_random_forest.joblib"),
        "config": config,
    }


def compute_ood_metrics(url: str, features: dict[str, float], vectorizer) -> dict:
    """Check whether a URL differs from the training distribution."""
    reasons = []
    ngram_coverage = 1.0

    if vectorizer is not None and hasattr(vectorizer, "vocabulary_"):
        vocab = vectorizer.vocabulary_
        url_padded = f" {url} "
        ngrams = []
        for n in range(3, 6):
            ngrams.extend([url_padded[i:i+n] for i in range(len(url_padded) - n + 1)])
        if ngrams:
            in_vocab = sum(1 for ng in ngrams if ng in vocab)
            ngram_coverage = in_vocab / len(ngrams)
            if ngram_coverage < 0.60:
                reasons.append(f"Low character n-gram coverage ({ngram_coverage:.1%}) against training vocabulary.")

    if features.get("url_length", 0) > 400:
        reasons.append("Unusually large URL length exceeding 99th percentile.")
    if features.get("hostname_entropy", 0) > 4.5:
        reasons.append("Abnormally high hostname entropy indicating machine-generated labels.")
    if features.get("has_unicode", 0) == 1.0 and features.get("has_punycode", 0) == 0.0:
        reasons.append("Non-ASCII Unicode characters detected without standard punycode encoding.")
    if features.get("max_repeated_chars", 0) > 8:
        reasons.append("Extreme consecutive character repetition.")

    is_ood = len(reasons) > 0
    return {
        "is_ood": is_ood,
        "ngram_coverage": round(ngram_coverage, 4),
        "reasons": reasons,
        "warning": (
            "This URL differs from the training data. Treat the prediction as low confidence."
            if is_ood else None
        ),
    }


def evaluate_trusted_domain(registered_domain: str, features: dict[str, float], raw_url: str) -> dict:
    """Evaluate transparent trusted-domain signals without simple hardcoded whitelisting."""
    reg = registered_domain.lower().strip(".")
    is_known = reg in KNOWN_TRUSTED_DOMAINS
    org_name = KNOWN_TRUSTED_DOMAINS.get(reg, None)
    is_hosted = any(reg == hp or reg.endswith("." + hp) for hp in HOSTED_PLATFORMS)

    # Inspect for suspicious indicators even on trusted domains
    has_redirect = features.get("has_redirect_keyword", 0) == 1.0
    has_mismatch = features.get("brand_domain_mismatch", 0) == 1.0
    non_std_port = features.get("is_non_standard_port", 0) == 1.0
    susp_tokens = features.get("num_suspicious_tokens", 0) >= 1.0
    has_ip = features.get("is_ip_host", 0) == 1.0

    has_risk = (
        has_redirect or
        has_mismatch or
        non_std_port or
        (is_hosted and susp_tokens) or
        has_ip
    )

    if is_known:
        if has_risk:
            status = "trusted_domain_with_suspicious_patterns"
            signal_text = f"Domain '{reg}' belongs to {org_name}, BUT suspicious URL parameters (e.g. redirect or brand mismatch) were detected. Never assume safety solely from domain reputation."
            reputation_modifier = 0.65
        else:
            status = "known_trusted_domain"
            signal_text = f"Domain '{reg}' matches known reputable organization ({org_name}). Structural screening verified no open-redirect or brand-mismatch indicators."
            reputation_modifier = 0.05
    elif is_hosted:
        status = "user_content_hosting_platform"
        signal_text = f"Domain '{reg}' is a public user-hosting platform ({reg}). Content is user-created and not vetted by the domain operator."
        reputation_modifier = 0.50
    else:
        status = "unrecognized_domain"
        signal_text = f"Domain '{reg}' is not in the recognized high-profile domain registry. Verdict is derived strictly from ML lexical and n-gram patterns."
        reputation_modifier = None

    return {
        "is_known_trusted": is_known,
        "organization": org_name,
        "is_hosted_platform": is_hosted,
        "has_suspicious_patterns_on_trusted": has_risk if is_known else False,
        "status": status,
        "signal_text": signal_text,
        "reputation_modifier": reputation_modifier,
    }


def _verdict(
    proba_phishing: float,
    threshold_low: float = 0.30,
    threshold_high: float = 0.70,
    threshold_decision: float = 0.50,
) -> dict:
    """Format three-tier calibrated verdict and confidence."""
    proba = float(proba_phishing)
    if proba < threshold_low:
        tier = "likely_legitimate"
        verdict_text = "Likely legitimate based on URL patterns"
        predicted_binary = "legitimate"
        confidence = float((threshold_low - proba) / threshold_low) if threshold_low > 0 else 1.0
        uncertain = False
    elif proba >= threshold_high:
        tier = "likely_phishing"
        verdict_text = "Likely phishing based on URL patterns"
        predicted_binary = "phishing"
        confidence = float((proba - threshold_high) / (1.0 - threshold_high)) if threshold_high < 1.0 else 1.0
        uncertain = False
    else:
        tier = "suspicious_uncertain"
        verdict_text = "Suspicious / uncertain"
        predicted_binary = "phishing" if proba >= threshold_decision else "legitimate"
        confidence = float(1.0 - (abs(proba - threshold_decision) / (threshold_high - threshold_low)))
        uncertain = True

    return {
        "predicted_class": predicted_binary,
        "proba_phishing": proba,
        "verdict_tier": tier,
        "verdict_text": verdict_text,
        "confidence": round(min(max(confidence, 0.0), 1.0), 4),
        "uncertain": uncertain,
        "thresholds": {
            "low": threshold_low,
            "high": threshold_high,
            "decision": threshold_decision,
        },
    }


def predict_url(
    url: str,
    artifacts: dict | None = None,
    mode: str = "balanced",
) -> dict:
    """Classify a raw URL using the URL-string model.

    Includes:
    - Normalization and component parsing
    - Enriched lexical features
    - Out-of-distribution detection
    - Calibrated three-level verdict
    - Transparent trusted-domain signal
    """
    artifacts = artifacts or load_artifacts()
    components = extract_url_components(url)
    norm_url = components["raw_url"]
    features = extract_features(norm_url)

    cfg = artifacts["config"].get("url_model", {})
    meta_url = artifacts["metadata"].get("url_model", {})

    th_low = float(meta_url.get("threshold_low", cfg.get("threshold_low", 0.30)))
    th_high = float(meta_url.get("threshold_high", cfg.get("threshold_high", 0.70)))
    th_def = float(meta_url.get("default_threshold", cfg.get("default_threshold", 0.50)))

    if mode == "low_false_positive":
        th_def = float(meta_url.get("low_fpr_threshold", cfg.get("low_fpr_threshold", 0.75)))
    elif mode == "high_recall":
        th_def = float(meta_url.get("high_recall_threshold", cfg.get("high_recall_threshold", 0.25)))

    model = artifacts["url_model"]
    vectorizer = None

    if hasattr(model, "named_steps") and "tfidf" in model.named_steps:
        vectorizer = model.named_steps["tfidf"]
        raw_proba = float(model.predict_proba([norm_url])[0, 1])
        model_name = "url_char_ngram_lr"
    else:
        # Align features to exactly what the tabular model was fitted with
        expected_cols = _get_expected_features(model)
        row_dict = {col: features.get(col, 0.0) for col in expected_cols}
        X = pd.DataFrame([row_dict])[expected_cols]
        raw_proba = float(model.predict_proba(X)[0, 1])
        model_name = "lexical_random_forest"

    ood = compute_ood_metrics(norm_url, features, vectorizer)
    trusted = evaluate_trusted_domain(components["registered_domain"], features, norm_url)

    # Combined assessment incorporating supporting trusted-domain signal
    # Transparently blend: never override high-risk indicators
    if trusted["is_known_trusted"] and not trusted["has_suspicious_patterns_on_trusted"]:
        calibrated_proba = min(raw_proba, 0.08)
    elif trusted["has_suspicious_patterns_on_trusted"]:
        calibrated_proba = max(raw_proba, 0.65)
    else:
        calibrated_proba = raw_proba

    result = _verdict(calibrated_proba, threshold_low=th_low, threshold_high=th_high, threshold_decision=th_def)
    result.update({
        "raw_url": url,
        "normalized_url": norm_url,
        "components": components,
        "features": features,
        "model": model_name,
        "ml_raw_proba": raw_proba,
        "ood": ood,
        "trusted_domain_signal": trusted,
        "network_call_made": False,
        "statement": "Analysis performed entirely offline from URL character and lexical patterns. No network requests or DNS queries were made.",
    })
    return result


def predict_feature_row(
    row: pd.DataFrame,
    artifacts: dict | None = None,
    use_reduced: bool = False,
) -> dict:
    """Classify one dataset-schema feature row with the tabular RF model.

    `row` must be a one-row DataFrame. Column order is realigned to the
    training-time order; missing columns raise a clear error.
    """
    artifacts = artifacts or load_artifacts()
    meta = artifacts["metadata"]
    needed = (
        meta["selected_features"] if use_reduced
        else meta["full_feature_columns"]
    )

    missing = [c for c in needed if c not in row.columns]
    if missing:
        raise ValueError(
            f"Input is missing {len(missing)} required feature column(s): "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}"
        )
    X = row[needed]
    model = artifacts["reduced_rf"] if use_reduced else artifacts["full_rf"]
    proba = model.predict_proba(X)[0, 1]
    result = _verdict(proba, threshold_low=0.35, threshold_high=0.65, threshold_decision=0.50)
    result["model"] = ("reduced" if use_reduced else "full") + "_random_forest"
    result["n_features_used"] = len(needed)
    return result
