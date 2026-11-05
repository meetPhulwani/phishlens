"""Inference helpers: load saved artifacts and run offline predictions.

Two supported modes
-------------------
1. Raw URL analysis   - lexical URL-string model (src/url_features.py).
2. CSV feature-row    - full or reduced tabular model using the dataset's
                        precomputed feature schema.

No network requests are ever made: predictions use only the input itself.
"""

from __future__ import annotations

import ipaddress
import json
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd

from src.data_loader import PROJECT_ROOT, load_config
from src.url_features import FEATURE_ORDER, extract_features, validate_url

UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.35, 0.65


class ArtifactsMissingError(FileNotFoundError):
    """Raised when trained artifacts are absent (run `python -m src.train`)."""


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
    metadata = json.loads(meta_path.read_text())

    def _load(name: str):
        path = models_dir / name
        if not path.exists():
            raise ArtifactsMissingError(f"Missing model artifact: {path}")
        return joblib.load(path)

    return {
        "metadata": metadata,
        "url_model": _load("lexical_random_forest.joblib"),
        "full_rf": _load("full_random_forest.joblib"),
        "reduced_rf": _load("reduced_random_forest.joblib"),
        "config": config,
    }


def _verdict(proba_phishing: float) -> dict:
    label = "phishing" if proba_phishing >= 0.5 else "legitimate"
    uncertain = UNCERTAIN_LOW <= proba_phishing <= UNCERTAIN_HIGH
    return {
        "predicted_class": label,
        "proba_phishing": float(proba_phishing),
        "uncertain": bool(uncertain),
    }


def _www_equivalent(url: str) -> str | None:
    """Return the www. form of an apex hostname, or None if not applicable.

    The training legitimate class is dominated by https://www.* homepages, so
    example.com and www.example.com (the same site) would otherwise get
    opposite scores. This alias is only used at inference and is reported.
    """
    parsed = urlparse(url)
    host = parsed.hostname or ""
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass
    labels = [p for p in host.split(".") if p]
    if len(labels) != 2:
        return None
    www_host = "www." + host
    netloc = parsed.netloc
    if "@" in netloc:
        return None
    new_netloc = netloc.replace(host, www_host, 1)
    return parsed._replace(netloc=new_netloc).geturl()


def _score_url(url: str, model) -> tuple[float, dict]:
    features = extract_features(url)
    X = pd.DataFrame([features])[FEATURE_ORDER]
    proba = float(model.predict_proba(X)[0, 1])
    return proba, features


def predict_url(url: str, artifacts: dict | None = None) -> dict:
    """Classify a raw URL with the lexical URL-string model.

    Raises URLValidationError for invalid input. The result includes the
    extracted features so the UI can show exactly what the model saw.
    """
    artifacts = artifacts or load_artifacts()
    normalized = validate_url(url)
    proba, features = _score_url(normalized, artifacts["url_model"])
    analyzed_as = normalized
    note = None

    alias = _www_equivalent(normalized)
    if alias:
        alias_proba, alias_features = _score_url(alias, artifacts["url_model"])
        # Same site, different public hostname form. Prefer the www. score
        # when it is clearly more benign, because that matches how legitimate
        # records appear in the training data.
        if alias_proba + 0.15 < proba:
            proba = alias_proba
            features = alias_features
            analyzed_as = alias
            note = (
                f"Scored the equivalent address {alias} because "
                f"{normalized} and its www. form are the same site. "
                "Most legitimate training examples used a www. hostname."
            )

    result = _verdict(proba)
    result["features"] = features
    result["model"] = "lexical_random_forest"
    result["analyzed_as"] = analyzed_as
    result["note"] = note
    return result


def predict_feature_row(row: pd.DataFrame, artifacts: dict | None = None,
                        use_reduced: bool = False) -> dict:
    """Classify one dataset-schema feature row with the tabular RF model.

    `row` must be a one-row DataFrame. Column order is realigned to the
    training-time order; missing columns raise a clear error instead of being
    silently fabricated.
    """
    artifacts = artifacts or load_artifacts()
    meta = artifacts["metadata"]
    needed = (meta["selected_features"] if use_reduced
              else meta["full_feature_columns"])

    missing = [c for c in needed if c not in row.columns]
    if missing:
        raise ValueError(
            f"Input is missing {len(missing)} required feature column(s): "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}"
        )
    X = row[needed]  # realign to training order, drop extras
    model = artifacts["reduced_rf"] if use_reduced else artifacts["full_rf"]
    proba = model.predict_proba(X)[0, 1]
    result = _verdict(proba)
    result["model"] = ("reduced" if use_reduced else "full") + "_random_forest"
    result["n_features_used"] = len(needed)
    return result
