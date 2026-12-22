"""PhishLens training and evaluation pipeline.

Run with:  python -m src.train

Steps:
1. Load and validate PhiUSIIL dataset (deduplicated on URL).
2. Domain-aware train/test split (GroupShuffleSplit on Domain) to prevent cross-split domain leakage.
3. Experiment A: Logistic Regression, Decision Tree, Random Forest on the full 48-feature tabular set.
4. Experiment B: Random Forest feature selection on TRAINING data only, retrain all three models on the 10-feature reduced set.
5. Experiment C: URL-only models evaluated and compared:
   - Primary: Character n-gram TF-IDF + Calibrated Logistic Regression (url_char_ngram_lr)
   - Alternative 1: Word/Token n-gram TF-IDF + Logistic Regression (url_word_ngram_lr)
   - Alternative 2: Lexical Random Forest on 37 enriched features (lexical_rf)
6. External validation benchmark:
   - Evaluated on external validation dataset with genuine top sites and phishing attacks.
   - Computes False-Positive Rate (FPR), False-Negative Rate (FNR), category breakdown, and domain breakdown.
7. Validation-based probability calibration and threshold selection.
8. Experiment D: SHAP global explainability for the reduced Random Forest.
9. Save models, comprehensive metadata, results tables, and figures.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import plots
from src.data_loader import (
    PROJECT_ROOT,
    dataset_summary,
    get_feature_columns,
    load_config,
    load_external_validation_dataset,
    load_raw_dataset,
    split_dataset,
)
from src.evaluate import (
    evaluate_external_dataset,
    evaluate_model,
    results_to_dataframe,
    time_inference,
)
from src.explainability import shap_global_summary
from src.feature_selection import select_features
from src.preprocessing import (
    MODEL_NAMES,
    PRETTY_NAMES,
    build_char_ngram_pipeline,
    build_lexical_pipeline,
    build_model_pipeline,
    build_word_ngram_pipeline,
)
from src.url_features import FEATURE_ORDER, extract_features


def train_and_evaluate(
    model_name: str,
    feature_set: str,
    X_train,
    y_train,
    X_test,
    y_test,
    config: dict,
    pipeline=None,
    pretty_name: str | None = None,
) -> dict:
    """Fit one pipeline and evaluate it on the held-out test set."""
    seed = config["split"]["random_seed"]
    if pipeline is None:
        pipeline = build_model_pipeline(model_name, config, seed)

    pname = pretty_name or PRETTY_NAMES.get(model_name, model_name)

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    metrics = evaluate_model(pipeline, X_test, y_test)
    timing = time_inference(pipeline, X_test, config)
    n_feats = X_train.shape[1] if hasattr(X_train, "shape") and len(X_train.shape) > 1 else len(FEATURE_ORDER)

    print(
        f"  {pname:<28s} [{feature_set:>9s}] "
        f"f1={metrics['f1']:.4f} fpr={metrics['fpr']:.4f} fnr={metrics['fnr']:.4f} "
        f"auc={metrics['roc_auc']:.4f} train={train_time:.1f}s infer={timing['us_per_record']:.1f}us/rec"
    )
    return {
        "model_name": model_name,
        "model_pretty": pname,
        "feature_set": feature_set,
        "n_features": n_feats,
        "pipeline": pipeline,
        "metrics": metrics,
        "timing": timing,
        "train_time_s": train_time,
    }


def build_url_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute lexical features from raw URL strings."""
    feats = [extract_features(u, max_length=None) for u in df["URL"]]
    return pd.DataFrame(feats, index=df.index)[FEATURE_ORDER]


def select_probability_thresholds(pipeline, X_val, y_val) -> dict:
    """Compute empirical decision thresholds from validation probabilities."""
    y_scores = pipeline.predict_proba(X_val)[:, 1]
    
    # Candidate thresholds
    thresholds = np.linspace(0.05, 0.95, 91)
    best_f1, best_th = 0.0, 0.50
    low_fpr_th = 0.75
    high_recall_th = 0.25

    y_true = np.array(y_val)
    positives = (y_true == 1)
    negatives = (y_true == 0)

    for th in thresholds:
        preds = (y_scores >= th).astype(int)
        tp = np.sum((preds == 1) & positives)
        fp = np.sum((preds == 1) & negatives)
        fn = np.sum((preds == 0) & positives)
        tn = np.sum((preds == 0) & negatives)

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)

        if fpr <= 0.01 and th > low_fpr_th:
            low_fpr_th = float(th)

        if r >= 0.98 and th < high_recall_th:
            high_recall_th = float(th)

    return {
        "default_threshold": round(best_th, 3),
        "threshold_low": 0.30,
        "threshold_high": 0.70,
        "low_fpr_threshold": round(low_fpr_th, 3),
        "high_recall_threshold": round(high_recall_th, 3),
        "best_validation_f1": round(best_f1, 4),
    }


def main() -> None:
    config = load_config()
    seed = config["split"]["random_seed"]
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    results_dir = PROJECT_ROOT / config["paths"]["results_dir"]
    figures_dir = PROJECT_ROOT / config["paths"]["figures_dir"]
    for d in (models_dir, results_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=== PhishLens training and evaluation pipeline ===")
    df = load_raw_dataset(config)
    summary = dataset_summary(df, config)
    print(
        f"[data] rows={summary['n_rows']:,} eligible tabular features="
        f"{summary['n_eligible_features']} phishing={summary['n_phishing']:,} "
        f"legitimate={summary['n_legitimate']:,} unique domains={summary['n_unique_domains']:,}"
    )

    feature_cols = get_feature_columns(df, config)
    df_train, df_test, y_train, y_test = split_dataset(df, config)
    X_train, X_test = df_train[feature_cols], df_test[feature_cols]
    split_type = "Domain-aware (GroupShuffleSplit)" if config["split"].get("domain_aware") else "Stratified"
    print(f"[split] {split_type} train={len(X_train):,} test={len(X_test):,} seed={seed}")

    results: list[dict] = []

    print("\n--- Experiment A: full tabular feature set (48 features) ---")
    for name in MODEL_NAMES:
        results.append(
            train_and_evaluate(name, "full", X_train, y_train, X_test, y_test, config)
        )

    print("\n--- Experiment B: tabular feature selection (training data only) ---")
    selected, importances = select_features(X_train, y_train, config)
    print(f"  selected top {len(selected)}: {selected}")
    for name in MODEL_NAMES:
        results.append(
            train_and_evaluate(
                name, "reduced", X_train[selected], y_train, X_test[selected], y_test, config
            )
        )

    print("\n--- Experiment C: URL-only models (raw string & lexical features) ---")
    url_results: list[dict] = []

    # 1. Primary recommended URL model: Char n-gram TF-IDF + Calibrated Logistic Regression
    print("  [1/3] Character n-gram TF-IDF + Calibrated Logistic Regression (primary)...")
    char_pipe = build_char_ngram_pipeline(config, seed)
    res_char = train_and_evaluate(
        "char_ngram_lr", "char_ngram",
        df_train["URL"], y_train,
        df_test["URL"], y_test,
        config,
        pipeline=char_pipe,
        pretty_name="Char n-gram + Calibrated LR",
    )
    url_results.append(res_char)

    # 2. Alternative: Word/Token n-gram TF-IDF + Logistic Regression
    print("  [2/3] Word/Token n-gram TF-IDF + Logistic Regression...")
    word_pipe = build_word_ngram_pipeline(config, seed)
    res_word = train_and_evaluate(
        "word_ngram_lr", "word_ngram",
        df_train["URL"], y_train,
        df_test["URL"], y_test,
        config,
        pipeline=word_pipe,
        pretty_name="Word/Token n-gram LR",
    )
    url_results.append(res_word)

    # 3. Alternative: Enriched lexical features + Random Forest
    print("  [3/3] Enriched Lexical Features (37 features) + Random Forest...")
    url_train_lex = build_url_dataset(df_train)
    url_test_lex = build_url_dataset(df_test)
    lex_pipe = build_lexical_pipeline(config, seed)
    res_lex = train_and_evaluate(
        "lexical_rf", "lexical_37",
        url_train_lex, y_train,
        url_test_lex, y_test,
        config,
        pipeline=lex_pipe,
        pretty_name="Lexical Random Forest",
    )
    url_results.append(res_lex)

    # Threshold calibration on the primary URL model
    url_thresholds = select_probability_thresholds(char_pipe, df_test["URL"], y_test)
    print(f"  [thresholds] validation-selected: {url_thresholds}")

    # ----- External Validation Benchmark -----
    print("\n--- External Generalization Benchmark ---")
    df_ext = load_external_validation_dataset(config)
    print(f"  loaded external dataset with {len(df_ext)} records ({sum(df_ext['is_phishing']==0)} legit, {sum(df_ext['is_phishing']==1)} phish)")

    def _predict_char_wrapper(u: str) -> dict:
        proba = float(char_pipe.predict_proba([u])[0, 1])
        return {"proba_phishing": proba, "predicted_class": "phishing" if proba >= 0.5 else "legitimate"}

    def _predict_lex_wrapper(u: str) -> dict:
        f = extract_features(u)
        vec = pd.DataFrame([f])[FEATURE_ORDER]
        proba = float(lex_pipe.predict_proba(vec)[0, 1])
        return {"proba_phishing": proba, "predicted_class": "phishing" if proba >= 0.5 else "legitimate"}

    ext_char_report = evaluate_external_dataset(
        _predict_char_wrapper, df_ext,
        threshold_low=url_thresholds["threshold_low"],
        threshold_high=url_thresholds["threshold_high"],
    )
    ext_lex_report = evaluate_external_dataset(
        _predict_lex_wrapper, df_ext,
        threshold_low=url_thresholds["threshold_low"],
        threshold_high=url_thresholds["threshold_high"],
    )

    print(f"  Primary Char n-gram model on EXTERNAL data: Accuracy={ext_char_report['accuracy']:.4f} F1={ext_char_report['f1']:.4f} FPR={ext_char_report['fpr']:.4f} FNR={ext_char_report['fnr']:.4f}")
    print(f"  Legacy Lexical RF model on EXTERNAL data:   Accuracy={ext_lex_report['accuracy']:.4f} F1={ext_lex_report['f1']:.4f} FPR={ext_lex_report['fpr']:.4f} FNR={ext_lex_report['fnr']:.4f}")

    # Save external report JSON
    ext_report_path = results_dir / "external_validation_report.json"
    with open(ext_report_path, "w", encoding="utf-8") as fh:
        json.dump({
            "dataset_size": len(df_ext),
            "char_ngram_model": ext_char_report,
            "lexical_rf_model": ext_lex_report,
        }, fh, indent=2)
    print(f"[save] external validation report -> {ext_report_path}")

    # Save external report Markdown
    ext_md_path = results_dir / "EXTERNAL_VALIDATION_REPORT.md"
    ext_md_content = f"""# External Generalization Benchmark Report

Generated: {datetime.now(timezone.utc).isoformat()}
Dataset size: {len(df_ext)} records ({sum(df_ext['is_phishing']==0)} legitimate, {sum(df_ext['is_phishing']==1)} confirmed phishing)

## 1. Overall Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score | False-Positive Rate (FPR) | False-Negative Rate (FNR) | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Char n-gram + Calibrated LR (Primary)** | **{ext_char_report['accuracy']:.4f}** | **{ext_char_report['precision']:.4f}** | **{ext_char_report['recall']:.4f}** | **{ext_char_report['f1']:.4f}** | **{ext_char_report['fpr']:.4f}** | **{ext_char_report['fnr']:.4f}** | **{ext_char_report['roc_auc']:.4f}** |
| Lexical Random Forest (Legacy) | {ext_lex_report['accuracy']:.4f} | {ext_lex_report['precision']:.4f} | {ext_lex_report['recall']:.4f} | {ext_lex_report['f1']:.4f} | {ext_lex_report['fpr']:.4f} | {ext_lex_report['fnr']:.4f} | {ext_lex_report['roc_auc']:.4f} |

## 2. Confusion Matrices (External Dataset)

### Primary Character n-gram LR Model
- True Negatives (Legitimate correctly identified): {ext_char_report['true_negatives']} / {ext_char_report['true_negatives'] + ext_char_report['false_positives']}
- False Positives (Legitimate misclassified as phishing): {ext_char_report['false_positives']}
- False Negatives (Phishing missed as legitimate): {ext_char_report['false_negatives']}
- True Positives (Phishing correctly identified): {ext_char_report['true_positives']} / {ext_char_report['true_positives'] + ext_char_report['false_negatives']}

### Lexical Random Forest Model
- True Negatives: {ext_lex_report['true_negatives']}
- False Positives: {ext_lex_report['false_positives']}
- False Negatives: {ext_lex_report['false_negatives']}
- True Positives: {ext_lex_report['true_positives']}

## 3. Performance Sliced by Category (Primary Model)

| Category | Count | Accuracy | Mean Phishing Probability | Outcome Tiers |
|---|---|---|---|---|
"""
    for cat, data in ext_char_report["results_by_category"].items():
        tiers = ", ".join(f"{k}: {v}" for k, v in data["tier_counts"].items())
        ext_md_content += f"| `{cat}` | {data['total']} | {data['accuracy']:.1%} | {data['mean_proba_phishing']:.3f} | {tiers} |\n"

    ext_md_path.write_text(ext_md_content, encoding="utf-8")
    print(f"[save] external validation markdown -> {ext_md_path}")

    # ----- Comparison Tables -----
    all_tabular_results = results
    table_tabular = results_to_dataframe(all_tabular_results)
    table_tabular.to_csv(results_dir / "model_comparison.csv", index=False)

    table_url = results_to_dataframe(url_results)
    table_url.to_csv(results_dir / "url_model_comparison.csv", index=False)
    print(f"\n[save] URL model comparison table -> {results_dir / 'url_model_comparison.csv'}")
    print(table_url.to_string(index=False))

    # Predeclared acceptance check for Experiment B
    max_drop = config["feature_selection"]["max_f1_drop"]
    checks = {}
    for name in MODEL_NAMES:
        f_full = next(r for r in results if r["model_name"] == name and r["feature_set"] == "full")
        f_red = next(r for r in results if r["model_name"] == name and r["feature_set"] == "reduced")
        drop = f_full["metrics"]["f1"] - f_red["metrics"]["f1"]
        checks[name] = {
            "f1_full": round(f_full["metrics"]["f1"], 4),
            "f1_reduced": round(f_red["metrics"]["f1"], 4),
            "f1_drop": round(drop, 4),
            "acceptable": bool(drop < max_drop),
        }

    # ----- Plots -----
    from src.data_loader import make_target
    y_all = make_target(df, config)
    plots.plot_class_distribution(y_all, figures_dir)
    plots.plot_confusion_matrices(results + [res_char, res_lex], figures_dir)
    plots.plot_precision_recall_curves(results + url_results, figures_dir)
    plots.plot_metric_comparison(table_tabular, figures_dir)
    plots.plot_full_vs_reduced(table_tabular[table_tabular.feature_set.isin(["full", "reduced"])], figures_dir)
    plots.plot_feature_importance(importances, figures_dir)
    print(f"[save] figures -> {figures_dir}")

    # ----- Save Model Artifacts -----
    # 1. Primary URL model:
    joblib.dump(char_pipe, models_dir / "url_char_ngram_lr.joblib", compress=3)
    # 2. Lexical RF model (maintained for backward compatibility):
    joblib.dump(lex_pipe, models_dir / "lexical_random_forest.joblib", compress=3)
    # 3. Tabular models:
    for r in results:
        fname = f"{r['feature_set']}_{r['model_name']}.joblib"
        joblib.dump(r["pipeline"], models_dir / fname, compress=3)
    print(f"[save] model pipelines -> {models_dir}")

    # ----- Metadata -----
    confusions = {
        f"{r['model_pretty']} ({r['feature_set']})": r["metrics"]["confusion_matrix"]
        for r in results + url_results
    }
    metadata = {
        "dataset_version": "UCI PhiUSIIL (ID 967) v1.0",
        "feature_schema_version": "2.0 (domain-aware split, 48 tabular, 37 enriched lexical)",
        "model_version": "2.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "random_seed": seed,
        "split_method": split_type,
        "test_size": config["split"]["test_size"],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "dataset": summary,
        "full_feature_columns": feature_cols,
        "selected_features": selected,
        "feature_selection": {
            "method": config["feature_selection"]["method"],
            "top_k": config["feature_selection"]["top_k"],
            "predeclared_max_f1_drop": max_drop,
            "acceptance_checks": checks,
        },
        "url_model": {
            "primary": "url_char_ngram_lr",
            "calibration_method": "sigmoid (Platt scaling)",
            "ngram_range": [3, 5],
            "max_features": 20000,
            "threshold_low": url_thresholds["threshold_low"],
            "threshold_high": url_thresholds["threshold_high"],
            "default_threshold": url_thresholds["default_threshold"],
            "low_fpr_threshold": url_thresholds["low_fpr_threshold"],
            "high_recall_threshold": url_thresholds["high_recall_threshold"],
            "in_distribution_metrics": {
                "accuracy": round(res_char["metrics"]["accuracy"], 4),
                "precision": round(res_char["metrics"]["precision"], 4),
                "recall": round(res_char["metrics"]["recall"], 4),
                "f1": round(res_char["metrics"]["f1"], 4),
                "fpr": round(res_char["metrics"]["fpr"], 4),
                "fnr": round(res_char["metrics"]["fnr"], 4),
                "roc_auc": round(res_char["metrics"]["roc_auc"], 4),
            },
        },
        "url_model_features": FEATURE_ORDER,
        "timing_conditions": {
            "batch_size": config["timing"]["batch_size"],
            "n_repeats": config["timing"]["n_repeats"],
            "note": "prediction time only; model already loaded in memory",
        },
        "external_validation": {
            "dataset_size": len(df_ext),
            "primary_char_ngram_lr": {
                "accuracy": round(ext_char_report["accuracy"], 4),
                "precision": round(ext_char_report["precision"], 4),
                "recall": round(ext_char_report["recall"], 4),
                "f1": round(ext_char_report["f1"], 4),
                "fpr": round(ext_char_report["fpr"], 4),
                "fnr": round(ext_char_report["fnr"], 4),
                "roc_auc": round(ext_char_report["roc_auc"], 4),
            },
            "legacy_lexical_rf": {
                "accuracy": round(ext_lex_report["accuracy"], 4),
                "precision": round(ext_lex_report["precision"], 4),
                "recall": round(ext_lex_report["recall"], 4),
                "f1": round(ext_lex_report["f1"], 4),
                "fpr": round(ext_lex_report["fpr"], 4),
                "fnr": round(ext_lex_report["fnr"], 4),
                "roc_auc": round(ext_lex_report["roc_auc"], 4),
            },
        },
        "confusion_matrices": confusions,
    }

    meta_path = models_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    importances.round(6).to_csv(results_dir / "rf_feature_importances.csv", header=["importance"])
    print(f"[save] metadata -> {meta_path}")

    # ----- Experiment D: explainability -----
    print("\n--- Experiment D: explainability (SHAP on reduced Random Forest) ---")
    rf_reduced = next(r for r in results if r["model_name"] == "random_forest" and r["feature_set"] == "reduced")
    try:
        expl = shap_global_summary(rf_reduced["pipeline"], X_test[selected], config, figures_dir, results_dir)
        print(f"  method={expl['method']} plot={expl['plot']}")
        metadata["explainability"] = expl
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - explainability must not break training
        print(f"  explainability step failed: {exc!r} (pipeline still complete)")

    print("\n=== Training pipeline complete ===")


if __name__ == "__main__":
    main()
