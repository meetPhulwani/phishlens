"""Model evaluation: metrics, confusion matrices and inference timing.

The positive class is phishing (is_phishing = 1). Precision and recall always
refer to the phishing class.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute the full metric set on the held-out test data."""
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1),
        "recall": recall_score(y_test, y_pred, pos_label=1),
        "f1": f1_score(y_test, y_pred, pos_label=1),
    }
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = roc_auc_score(y_test, y_score)
    else:
        metrics["roc_auc"] = float("nan")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    metrics["confusion_matrix"] = cm.tolist()  # rows: true legit, true phish
    return metrics


def time_inference(model, X_test: pd.DataFrame, config: dict) -> dict:
    """Time repeated predictions over a fixed batch (model already loaded).

    Measures prediction time only; model-loading time is excluded because the
    model object is already in memory. Returns milliseconds per batch and
    microseconds per record, plus the measurement conditions.
    """
    batch_size = min(config["timing"]["batch_size"], len(X_test))
    n_repeats = config["timing"]["n_repeats"]
    batch = X_test.iloc[:batch_size]

    model.predict(batch)  # warm-up (JIT caches, lazy allocations)

    times = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        model.predict(batch)
        times.append(time.perf_counter() - start)

    mean_s = float(np.mean(times))
    return {
        "batch_size": batch_size,
        "n_repeats": n_repeats,
        "ms_per_batch": mean_s * 1000,
        "us_per_record": mean_s / batch_size * 1e6,
    }


def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    """Flatten the per-run result dicts into the final comparison table."""
    rows = []
    for r in results:
        rows.append(
            {
                "model": r["model_pretty"],
                "feature_set": r["feature_set"],
                "n_features": r["n_features"],
                "accuracy": round(r["metrics"]["accuracy"], 4),
                "precision": round(r["metrics"]["precision"], 4),
                "recall": round(r["metrics"]["recall"], 4),
                "f1": round(r["metrics"]["f1"], 4),
                "roc_auc": round(r["metrics"]["roc_auc"], 4),
                "train_time_s": round(r["train_time_s"], 2),
                "inference_ms_per_1k": round(
                    r["timing"]["ms_per_batch"] / r["timing"]["batch_size"] * 1000, 2
                ),
            }
        )
    return pd.DataFrame(rows)
