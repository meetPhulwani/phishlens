"""Explainability: SHAP (preferred) with permutation-importance fallback.

Notes on interpretation
-----------------------
SHAP values describe how the trained model attributes a prediction to its
input features, under SHAP's additivity assumptions. They are NOT causal
statements about why a URL is malicious in the real world.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def shap_global_summary(model_pipeline, X_test: pd.DataFrame, config: dict,
                        figures_dir: Path, results_dir: Path) -> dict:
    """SHAP TreeExplainer summary for a tree pipeline. Returns metadata.

    Falls back to permutation importance if SHAP fails for any reason.
    """
    sample_size = min(config["explainability"]["shap_sample_size"], len(X_test))
    seed = config["split"]["random_seed"]
    X_sample = X_test.sample(sample_size, random_state=seed)

    try:
        import shap

        clf = model_pipeline.named_steps["clf"]
        # The tree pipeline's imputer is a passthrough transform numerically
        # (no missing values in the data), but apply it for correctness.
        X_trans = pd.DataFrame(
            model_pipeline.named_steps["imputer"].transform(X_sample),
            columns=X_sample.columns,
        )
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_trans)
        # Binary classification: take the phishing-class (1) values.
        if isinstance(shap_values, list):
            sv = shap_values[1]
        elif shap_values.ndim == 3:
            sv = shap_values[:, :, 1]
        else:
            sv = shap_values

        plt.figure()
        shap.summary_plot(sv, X_trans, show=False, max_display=15)
        fig = plt.gcf()
        fig.tight_layout()
        shap_path = figures_dir / "shap_summary.png"
        fig.savefig(shap_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=X_trans.columns)
        mean_abs = mean_abs.sort_values(ascending=False)
        ranking_path = results_dir / "shap_global_importance.json"
        ranking_path.write_text(json.dumps(mean_abs.round(5).to_dict(), indent=2))

        return {
            "method": "shap_tree_explainer",
            "sample_size": sample_size,
            "plot": str(shap_path),
            "ranking_file": str(ranking_path),
            "top_features": mean_abs.head(10).round(4).to_dict(),
        }
    except Exception as exc:  # noqa: BLE001 - SHAP is an optional extension
        print(f"[explainability] SHAP failed ({exc!r}); using permutation importance.")
        return permutation_fallback(model_pipeline, X_sample, config,
                                    figures_dir, results_dir)


def permutation_fallback(model_pipeline, X_sample: pd.DataFrame, config: dict,
                         figures_dir: Path, results_dir: Path,
                         y_sample: pd.Series | None = None) -> dict:
    """Permutation importance on a held-out sample (lightweight fallback)."""
    if y_sample is None:
        raise ValueError("permutation_fallback requires y_sample labels")
    seed = config["split"]["random_seed"]
    result = permutation_importance(model_pipeline, X_sample, y_sample,
                                    n_repeats=5, random_state=seed, scoring="f1")
    imp = pd.Series(result.importances_mean, index=X_sample.columns)
    imp = imp.sort_values(ascending=False)

    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color="#264653")
    ax.set_xlabel("Mean F1 decrease when permuted")
    ax.set_title("Permutation importance (test sample)")
    fig.tight_layout()
    path = figures_dir / "permutation_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    ranking_path = results_dir / "permutation_importance.json"
    ranking_path.write_text(json.dumps(imp.round(5).to_dict(), indent=2))
    return {
        "method": "permutation_importance",
        "sample_size": len(X_sample),
        "plot": str(path),
        "ranking_file": str(ranking_path),
        "top_features": imp.head(10).round(4).to_dict(),
    }


def local_explanation(model_pipeline, X_row: pd.DataFrame) -> pd.Series | None:
    """SHAP attribution for a single record (phishing class). None if SHAP fails."""
    try:
        import shap

        clf = model_pipeline.named_steps["clf"]
        X_trans = pd.DataFrame(
            model_pipeline.named_steps["imputer"].transform(X_row),
            columns=X_row.columns,
        )
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_trans)
        if isinstance(sv, list):
            vals = sv[1][0]
        elif np.asarray(sv).ndim == 3:
            vals = sv[0, :, 1]
        else:
            vals = sv[0]
        contrib = pd.Series(vals, index=X_row.columns)
        return contrib.sort_values(key=abs, ascending=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[explainability] local SHAP failed: {exc!r}")
        return None
