"""Feature selection using training data only (no test-set leakage).

Method: impurity-based feature importances from a Random Forest fitted on the
training split. The top-k features (k from config) form the reduced set used
in Experiment B. The test set is never touched during selection.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict,
) -> tuple[list[str], pd.Series]:
    """Return (selected_feature_names, full_importance_ranking).

    Importances are computed on the training split only.
    """
    fs_cfg = config["feature_selection"]
    seed = config["split"]["random_seed"]

    rf = RandomForestClassifier(
        n_estimators=config["models"]["random_forest"]["n_estimators"],
        n_jobs=config["models"]["random_forest"]["n_jobs"],
        random_state=seed,
    )
    rf.fit(X_train, y_train)

    importances = pd.Series(rf.feature_importances_, index=X_train.columns)
    importances = importances.sort_values(ascending=False)

    top_k = fs_cfg["top_k"]
    selected = importances.head(top_k).index.tolist()
    return selected, importances
