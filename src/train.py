"""PhishLens training pipeline.

Run with:  python -m src.train

Steps
-----
1. Load and validate the PhiUSIIL dataset (deduplicated on URL).
2. Stratified 80/20 train/test split (seed from config).
3. Experiment A: Logistic Regression, Decision Tree, Random Forest on the
   full eligible feature set.
4. Experiment B: Random-Forest feature selection on TRAINING data only,
   retrain all three models on the reduced set.
5. URL-string model: lexical features recomputed from the raw URL strings
   (same train/test rows), Random Forest classifier.
6. Experiment C: SHAP global explainability for the reduced Random Forest.
7. Save models, metadata, the comparison table and all plots.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src import plots
from src.data_loader import (
    PROJECT_ROOT,
    dataset_summary,
    get_feature_columns,
    load_config,
    load_raw_dataset,
    split_dataset,
)
from src.evaluate import evaluate_model, results_to_dataframe, time_inference
from src.explainability import shap_global_summary
from src.feature_selection import select_features
from src.preprocessing import MODEL_NAMES, PRETTY_NAMES, build_model_pipeline
from src.url_features import FEATURE_ORDER, extract_features


def train_and_evaluate(model_name: str, feature_set: str, X_train, y_train,
                       X_test, y_test, config: dict) -> dict:
    """Fit one pipeline and evaluate it on the shared test set."""
    seed = config["split"]["random_seed"]
    pipeline = build_model_pipeline(model_name, config, seed)

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    metrics = evaluate_model(pipeline, X_test, y_test)
    timing = time_inference(pipeline, X_test, config)
    print(
        f"  {PRETTY_NAMES[model_name]:<20s} [{feature_set:>7s}] "
        f"f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f} "
        f"train={train_time:.1f}s infer={timing['us_per_record']:.1f}us/rec"
    )
    return {
        "model_name": model_name,
        "model_pretty": PRETTY_NAMES[model_name],
        "feature_set": feature_set,
        "n_features": X_train.shape[1],
        "pipeline": pipeline,
        "metrics": metrics,
        "timing": timing,
        "train_time_s": train_time,
    }


def build_url_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute lexical features from the raw URL strings of the dataset."""
    feats = [extract_features(u, max_length=None) for u in df["URL"]]
    return pd.DataFrame(feats, index=df.index)[FEATURE_ORDER]


def main() -> None:
    config = load_config()
    seed = config["split"]["random_seed"]
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    results_dir = PROJECT_ROOT / config["paths"]["results_dir"]
    figures_dir = PROJECT_ROOT / config["paths"]["figures_dir"]
    for d in (models_dir, results_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=== PhishLens training pipeline ===")
    df = load_raw_dataset(config)
    summary = dataset_summary(df, config)
    print(f"[data] rows={summary['n_rows']:,} eligible features="
          f"{summary['n_eligible_features']} phishing={summary['n_phishing']:,} "
          f"legitimate={summary['n_legitimate']:,}")

    feature_cols = get_feature_columns(df, config)
    df_train, df_test, y_train, y_test = split_dataset(df, config)
    X_train, X_test = df_train[feature_cols], df_test[feature_cols]
    print(f"[split] train={len(X_train):,} test={len(X_test):,} seed={seed}")

    results: list[dict] = []

    print("\n--- Experiment A: full feature set ---")
    for name in MODEL_NAMES:
        results.append(train_and_evaluate(name, "full", X_train, y_train,
                                          X_test, y_test, config))

    print("\n--- Experiment B: feature selection (training data only) ---")
    selected, importances = select_features(X_train, y_train, config)
    print(f"  selected top {len(selected)}: {selected}")
    for name in MODEL_NAMES:
        results.append(train_and_evaluate(name, "reduced",
                                          X_train[selected], y_train,
                                          X_test[selected], y_test, config))

    print("\n--- URL-string model (lexical features only) ---")
    url_train = build_url_dataset(df_train)
    url_test = build_url_dataset(df_test)
    url_result = train_and_evaluate("random_forest", "lexical",
                                    url_train, y_train, url_test, y_test, config)

    # ----- results table -----
    table = results_to_dataframe(results + [url_result])
    table_path = results_dir / "model_comparison.csv"
    table.to_csv(table_path, index=False)
    print(f"\n[save] results table -> {table_path}")
    print(table.to_string(index=False))

    # Predeclared acceptance check for Experiment B.
    max_drop = config["feature_selection"]["max_f1_drop"]
    checks = {}
    for name in MODEL_NAMES:
        f_full = next(r for r in results
                      if r["model_name"] == name and r["feature_set"] == "full")
        f_red = next(r for r in results
                     if r["model_name"] == name and r["feature_set"] == "reduced")
        drop = f_full["metrics"]["f1"] - f_red["metrics"]["f1"]
        checks[name] = {"f1_full": round(f_full["metrics"]["f1"], 4),
                        "f1_reduced": round(f_red["metrics"]["f1"], 4),
                        "f1_drop": round(drop, 4),
                        "acceptable": bool(drop < max_drop)}

    # ----- plots -----
    from src.data_loader import make_target
    y_all = make_target(df, config)
    plots.plot_class_distribution(y_all, figures_dir)
    plots.plot_confusion_matrices(results + [url_result], figures_dir)
    plots.plot_metric_comparison(table, figures_dir)
    plots.plot_full_vs_reduced(table[table.feature_set.isin(["full", "reduced"])],
                               figures_dir)
    plots.plot_feature_importance(importances, figures_dir)
    print(f"[save] figures -> {figures_dir}")

    # ----- artifacts -----
    for r in results + [url_result]:
        fname = f"{r['feature_set']}_{r['model_name']}.joblib"
        joblib.dump(r["pipeline"], models_dir / fname, compress=3)
    print(f"[save] model pipelines -> {models_dir}")

    confusions = {f"{r['model_pretty']} ({r['feature_set']})":
                  r["metrics"]["confusion_matrix"] for r in results + [url_result]}
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "random_seed": seed,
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
        "url_model_features": FEATURE_ORDER,
        "timing_conditions": {
            "batch_size": config["timing"]["batch_size"],
            "n_repeats": config["timing"]["n_repeats"],
            "note": "prediction time only; model already loaded in memory",
        },
        "confusion_matrices": confusions,
    }
    meta_path = models_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))
    importances.round(6).to_csv(results_dir / "rf_feature_importances.csv",
                                header=["importance"])
    print(f"[save] metadata -> {meta_path}")

    # ----- Experiment C: explainability -----
    print("\n--- Experiment C: explainability (SHAP on reduced Random Forest) ---")
    rf_reduced = next(r for r in results if r["model_name"] == "random_forest"
                      and r["feature_set"] == "reduced")
    try:
        expl = shap_global_summary(rf_reduced["pipeline"], X_test[selected],
                                   config, figures_dir, results_dir)
        print(f"  method={expl['method']} plot={expl['plot']}")
        metadata["explainability"] = expl
        meta_path.write_text(json.dumps(metadata, indent=2))
    except Exception as exc:  # noqa: BLE001 - explainability must not break training
        print(f"  explainability step failed: {exc!r} (pipeline still complete)")

    print("\n=== done ===")


if __name__ == "__main__":
    main()
