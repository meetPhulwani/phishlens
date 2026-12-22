"""Plot generation for PhishLens experiment results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

CLASS_NAMES = ["Legitimate (0)", "Phishing (1)"]


def _save(fig, figures_dir: Path, name: str) -> Path:
    path = figures_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_class_distribution(y: pd.Series, figures_dir: Path) -> Path:
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(CLASS_NAMES, counts.values, color=["#2a9d8f", "#e76f51"])
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:,}",
                ha="center", va="bottom")
    ax.set_ylabel("Records")
    ax.set_title("Class distribution (positive class = phishing)")
    return _save(fig, figures_dir, "class_distribution.png")


def plot_confusion_matrices(results: list[dict], figures_dir: Path) -> Path:
    n = len(results)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
    axes = np.atleast_2d(axes)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, r in zip(axes.flat, results):
        cm = np.array(r["metrics"]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        ax.set_title(f"{r['model_pretty']}\n({r['feature_set']})", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle("Confusion matrices (test set)", y=1.0)
    return _save(fig, figures_dir, "confusion_matrices.png")


def plot_precision_recall_curves(results: list[dict], figures_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        pr = r["metrics"].get("pr_curve")
        if pr and "precision" in pr and "recall" in pr:
            pr_auc = r["metrics"].get("pr_auc", 0.0)
            label = f"{r['model_pretty']} ({r['feature_set']}) PR-AUC={pr_auc:.4f}"
            ax.plot(pr["recall"], pr["precision"], label=label, lw=1.8)
    ax.set_xlabel("Recall (Phishing)")
    ax.set_ylabel("Precision (Phishing)")
    ax.set_title("Precision-Recall Curves (Test Set)")
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, figures_dir, "precision_recall_curves.png")


def plot_metric_comparison(table: pd.DataFrame, figures_dir: Path) -> Path:
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    full = table[table["feature_set"] == "full"]
    melted = full.melt(id_vars="model", value_vars=metrics,
                       var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=melted, x="metric", y="score", hue="model", ax=ax)
    ax.set_ylim(0.9, 1.001)
    ax.set_title("Model comparison, full feature set (test set)")
    ax.legend(loc="lower right")
    return _save(fig, figures_dir, "model_metric_comparison.png")


def plot_full_vs_reduced(table: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(data=table, x="model", y="f1", hue="feature_set", ax=axes[0])
    axes[0].set_ylim(0.9, 1.001)
    axes[0].set_title("F1-score: full vs reduced features")
    sns.barplot(data=table, x="model", y="inference_ms_per_1k",
                hue="feature_set", ax=axes[1])
    axes[1].set_title("Inference time (ms per 1,000 records)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=10)
    return _save(fig, figures_dir, "full_vs_reduced.png")


def plot_feature_importance(importances: pd.Series, figures_dir: Path,
                            top_n: int = 20,
                            name: str = "feature_importance.png",
                            title: str | None = None) -> Path:
    top = importances.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(top))))
    ax.barh(top.index, top.values, color="#264653")
    ax.set_xlabel("Importance")
    ax.set_title(title or f"Top {len(top)} features (Random Forest importance, training data)")
    return _save(fig, figures_dir, name)
