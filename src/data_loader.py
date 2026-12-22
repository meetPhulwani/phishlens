"""Dataset loading, validation and train/test splitting for PhishLens.

Dataset: UCI PhiUSIIL Phishing URL Dataset (id 967).
Source:  https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset
Raw target column ``label``: 1 = legitimate, 0 = phishing.
PhishLens inverts this so that ``is_phishing`` = 1 is the positive class.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_raw_dataset(config: dict) -> pd.DataFrame:
    """Load the raw CSV, validate the schema, and deduplicate URLs."""
    csv_path = PROJECT_ROOT / config["dataset"]["csv_path"]
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}.\n"
            "Download it from "
            "https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset "
            "and place the CSV at the path configured in config/config.yaml."
        )
    df = pd.read_csv(csv_path)

    target = config["dataset"]["target_column"]
    if target not in df.columns:
        raise ValueError(f"Expected target column '{target}' not in dataset.")
    labels = set(df[target].unique())
    if not labels <= {0, 1}:
        raise ValueError(f"Unexpected label values: {labels}; expected {{0, 1}}.")

    # Duplicate URLs can leak between train and test; keep the first record.
    if "URL" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset="URL", keep="first").reset_index(drop=True)
        dropped = before - len(df)
        if dropped:
            print(f"[data] dropped {dropped} duplicate-URL rows ({before} -> {len(df)})")

    # Optional stratified subsample for constrained machines.
    sample_size = config["dataset"].get("sample_size")
    if sample_size and sample_size < len(df):
        df, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df[target],
            random_state=config["split"]["random_seed"],
        )
        df = df.reset_index(drop=True)
        print(f"[data] using stratified subsample of {len(df)} rows")

    return df


def load_external_validation_dataset(config: dict | None = None) -> pd.DataFrame:
    """Load the external validation URL dataset."""
    config = config or load_config()
    ext_path = PROJECT_ROOT / config.get("external_validation", {}).get(
        "csv_path", "data/external_validation_urls.csv"
    )
    if not ext_path.exists():
        raise FileNotFoundError(f"External validation dataset not found at {ext_path}")
    return pd.read_csv(ext_path)


def get_feature_columns(df: pd.DataFrame, config: dict) -> list[str]:
    """Columns eligible as model inputs: numeric, non-identifier, non-leaky."""
    target = config["dataset"]["target_column"]
    excluded = set(config["columns"]["identifiers"]) | set(config["columns"]["leakage"])
    excluded.add(target)
    feature_cols = [c for c in df.columns if c not in excluded]
    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Unexpected non-numeric feature columns: {non_numeric}")
    return feature_cols


def make_target(df: pd.DataFrame, config: dict) -> pd.Series:
    """Return ``is_phishing``: 1 = phishing (positive class), 0 = legitimate."""
    raw = df[config["dataset"]["target_column"]]
    return (1 - raw).rename("is_phishing")


def split_dataset(df: pd.DataFrame, config: dict):
    """Train/test split. Supports domain-aware grouping or stratified split.

    When ``domain_aware`` is True in config, GroupShuffleSplit on ``domain_column``
    ensures that URLs from the same registered domain never appear in both splits.
    Returns (df_train, df_test, y_train, y_test).
    """
    y = make_target(df, config)
    domain_aware = config["split"].get("domain_aware", False)
    domain_col = config["split"].get("domain_column", "Domain")

    if domain_aware and domain_col in df.columns:
        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=config["split"]["test_size"],
            random_state=config["split"]["random_seed"],
        )
        train_idx, test_idx = next(gss.split(df, y, groups=df[domain_col]))
        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_test = df.iloc[test_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        y_test = y.iloc[test_idx].reset_index(drop=True)
    else:
        df_train, df_test, y_train, y_test = train_test_split(
            df,
            y,
            test_size=config["split"]["test_size"],
            random_state=config["split"]["random_seed"],
            stratify=y if config["split"]["stratify"] else None,
        )
        df_train = df_train.reset_index(drop=True)
        df_test = df_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)

    return df_train, df_test, y_train, y_test


def dataset_summary(df: pd.DataFrame, config: dict) -> dict:
    """Metadata used by the report and the Streamlit overview page."""
    target = config["dataset"]["target_column"]
    y = make_target(df, config)
    domain_col = config["split"].get("domain_column", "Domain")
    unique_domains = int(df[domain_col].nunique()) if domain_col in df.columns else 0
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_eligible_features": len(get_feature_columns(df, config)),
        "n_phishing": int((y == 1).sum()),
        "n_legitimate": int((y == 0).sum()),
        "n_unique_domains": unique_domains,
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "raw_target_column": target,
        "positive_class": "phishing (is_phishing = 1, raw label = 0)",
        "excluded_identifiers": config["columns"]["identifiers"],
        "excluded_leakage": config["columns"]["leakage"],
        "domain_aware_split": bool(config["split"].get("domain_aware", False)),
    }
