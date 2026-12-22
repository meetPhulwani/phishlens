"""Model evaluation: metrics, confusion matrices, FPR/FNR and external generalization.

The positive class is phishing (is_phishing = 1). Precision, recall, and F1 always
refer to the phishing class. False-positive rate measures legitimate URLs misclassified
as phishing; false-negative rate measures phishing URLs missed as legitimate.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5) -> dict:
    """Compute comprehensive evaluation metrics including FPR and FNR on held-out test data."""
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
        y_pred = (y_score >= threshold).astype(int)
        try:
            roc_auc = float(roc_auc_score(y_test, y_score))
        except ValueError:
            roc_auc = float("nan")
        try:
            pr_auc = float(average_precision_score(y_test, y_score))
        except ValueError:
            pr_auc = float("nan")
    else:
        y_pred = model.predict(X_test)
        y_score = None
        roc_auc = float("nan")
        pr_auc = float("nan")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fpr": fpr,
        "fnr": fnr,
        "threshold": threshold,
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }

    if y_score is not None and len(np.unique(y_test)) > 1:
        p_curve, r_curve, th_curve = precision_recall_curve(y_test, y_score)
        # Store a sampled subset of PR curve points for compact reporting/plots
        indices = np.linspace(0, len(th_curve) - 1, min(50, len(th_curve)), dtype=int)
        metrics["pr_curve"] = {
            "precision": [float(p_curve[i]) for i in indices],
            "recall": [float(r_curve[i]) for i in indices],
            "thresholds": [float(th_curve[i]) for i in indices],
        }

    return metrics


def evaluate_external_dataset(
    predict_fn: Callable[[str], dict],
    df_external: pd.DataFrame,
    threshold_low: float = 0.30,
    threshold_high: float = 0.70,
) -> dict:
    """Evaluate URL predictions against an external generalization benchmark.

    Reports:
    - Overall metrics (accuracy, precision, recall, f1, fpr, fnr)
    - Results sliced by category
    - Results sliced by domain
    - Three-level outcome distributions
    """
    results = []
    for _, row in df_external.iterrows():
        url = row["url"]
        y_true = int(row["is_phishing"])
        cat = row.get("category", "unknown")
        dom = row.get("domain", "")

        try:
            pred = predict_fn(url)
            proba = float(pred["proba_phishing"])
            verdict = pred.get("verdict_tier", pred["predicted_class"])
        except Exception as exc:
            proba = 0.5
            verdict = "error"

        # Binary decision at default threshold 0.5 for standard metrics
        y_pred = int(proba >= 0.5)

        # 3-level outcome
        if proba < threshold_low:
            tier = "likely_legitimate"
        elif proba >= threshold_high:
            tier = "likely_phishing"
        else:
            tier = "suspicious_uncertain"

        results.append({
            "url": url,
            "domain": dom,
            "category": cat,
            "y_true": y_true,
            "proba_phishing": proba,
            "y_pred": y_pred,
            "tier": tier,
            "is_correct_binary": (y_pred == y_true),
        })

    res_df = pd.DataFrame(results)

    y_true_all = res_df["y_true"]
    y_pred_all = res_df["y_pred"]
    y_proba_all = res_df["proba_phishing"]

    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    try:
        roc_auc = float(roc_auc_score(y_true_all, y_proba_all))
    except ValueError:
        roc_auc = float("nan")
    try:
        pr_auc = float(average_precision_score(y_true_all, y_proba_all))
    except ValueError:
        pr_auc = float("nan")

    # Category breakdown
    cat_summary = {}
    for cat, grp in res_df.groupby("category"):
        total = len(grp)
        correct = int(grp["is_correct_binary"].sum())
        cat_summary[cat] = {
            "total": total,
            "accuracy": round(correct / total, 4) if total > 0 else 0.0,
            "mean_proba_phishing": round(float(grp["proba_phishing"].mean()), 4),
            "tier_counts": grp["tier"].value_counts().to_dict(),
        }

    # Domain breakdown
    domain_summary = {}
    for dom, grp in res_df.groupby("domain"):
        total = len(grp)
        correct = int(grp["is_correct_binary"].sum())
        domain_summary[dom] = {
            "total": total,
            "accuracy": round(correct / total, 4) if total > 0 else 0.0,
            "y_true": int(grp["y_true"].iloc[0]),
            "mean_proba": round(float(grp["proba_phishing"].mean()), 4),
        }

    return {
        "total_records": int(len(res_df)),
        "accuracy": float(accuracy_score(y_true_all, y_pred_all)),
        "precision": float(precision_score(y_true_all, y_pred_all, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true_all, y_pred_all, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true_all, y_pred_all, pos_label=1, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fpr": fpr,
        "fnr": fnr,
        "confusion_matrix": cm.tolist(),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "tier_distribution": res_df["tier"].value_counts().to_dict(),
        "results_by_category": cat_summary,
        "results_by_domain": domain_summary,
        "detailed_predictions": results,
    }


def time_inference(model, X_test, config: dict) -> dict:
    """Time repeated predictions over a fixed batch (model already loaded).

    Measures prediction time only; model-loading time is excluded because the
    model object is already in memory. Returns milliseconds per batch and
    microseconds per record, plus the measurement conditions.
    """
    batch_size = min(config["timing"]["batch_size"], len(X_test))
    n_repeats = config["timing"]["n_repeats"]

    if isinstance(X_test, pd.DataFrame):
        batch = X_test.iloc[:batch_size]
    elif isinstance(X_test, (list, pd.Series)):
        batch = X_test[:batch_size]
    else:
        batch = X_test[:batch_size]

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
                "fpr": round(r["metrics"].get("fpr", 0.0), 4),
                "fnr": round(r["metrics"].get("fnr", 0.0), 4),
                "roc_auc": round(r["metrics"]["roc_auc"], 4) if not np.isnan(r["metrics"]["roc_auc"]) else None,
                "train_time_s": round(r["train_time_s"], 2),
                "inference_ms_per_1k": round(
                    r["timing"]["ms_per_batch"] / r["timing"]["batch_size"] * 1000, 2
                ),
            }
        )
    return pd.DataFrame(rows)
