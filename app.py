"""PhishLens Streamlit dashboard.

Launch with:  streamlit run app.py
Requires trained artifacts (run `python -m src.train` first).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_loader import PROJECT_ROOT, load_config
from src.predict import (
    ArtifactsMissingError,
    load_artifacts,
    predict_feature_row,
    predict_url,
)
from src.url_features import FEATURE_ORDER, URLValidationError

st.set_page_config(page_title="PhishLens", page_icon="🔎", layout="wide")

DISCLAIMER = (
    "PhishLens predictions come from patterns learned on the PhiUSIIL dataset, "
    "not from real-time threat intelligence. A URL predicted as *legitimate* "
    "may still be malicious. Never treat a prediction as a guarantee of safety."
)


@st.cache_resource
def get_artifacts():
    return load_artifacts()


@st.cache_data
def get_results_table() -> pd.DataFrame:
    config = load_config()
    path = PROJECT_ROOT / config["paths"]["results_dir"] / "model_comparison.csv"
    return pd.read_csv(path)


def figure(name: str) -> Path | None:
    config = load_config()
    path = PROJECT_ROOT / config["paths"]["figures_dir"] / name
    return path if path.exists() else None


def show_figure(name: str, caption: str | None = None):
    path = figure(name)
    if path:
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Figure `{name}` not found - run `python -m src.train`.")


# ----------------------------------------------------------------------------
try:
    artifacts = get_artifacts()
except ArtifactsMissingError as exc:
    st.error(str(exc))
    st.stop()

meta = artifacts["metadata"]
ds = meta["dataset"]

page = st.sidebar.radio(
    "PhishLens",
    ["Overview", "Model Performance", "URL Analysis", "Explainability"],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Trained {meta['created_utc'][:10]} · seed {meta['random_seed']} · "
    f"test set {meta['n_test']:,} records"
)

# ============================================================== Overview ====
if page == "Overview":
    st.title("🔎 PhishLens")
    st.subheader("Explainable and lightweight phishing URL detection")

    st.markdown(
        """
**Research question:** *How much can the feature set be reduced in phishing URL
classification while preserving detection performance, and what trade-offs emerge
between predictive performance, inference time, and interpretability?*

PhishLens is a reproducible experimental comparison, not a novel algorithm. It
trains three classical classifiers on the UCI **PhiUSIIL Phishing URL Dataset**,
compares the full feature set against a 10-feature reduced set selected with
training-data-only Random Forest importance, and explains predictions with SHAP.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records (after URL dedup)", f"{ds['n_rows']:,}")
    c2.metric("Eligible features", ds["n_eligible_features"])
    c3.metric("Phishing records", f"{ds['n_phishing']:,}")
    c4.metric("Legitimate records", f"{ds['n_legitimate']:,}")

    st.markdown(
        f"""
**Dataset.** [UCI PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset)
(235,795 raw records; {ds['n_rows']:,} after removing duplicate URLs).
Raw column `label` uses 1 = legitimate, 0 = phishing; PhishLens inverts it so
**phishing is the positive class** in every metric shown here.

**Excluded from training:** identifier/text columns
(`{'`, `'.join(ds['excluded_identifiers'])}`) and two leakage-prone columns
(`{'`, `'.join(ds['excluded_leakage'])}`): `URLSimilarityIndex` equals exactly
100 for every legitimate record, and `TLDLegitimateProb` is a target encoding
computed over the full dataset.

**Models trained:** Logistic Regression, Decision Tree, Random Forest - each on
the full ({ds['n_eligible_features']}) and reduced (10) feature sets, plus a
separate Random Forest on 15 lexical features computed from the raw URL string.
        """
    )
    show_figure("class_distribution.png")
    st.warning(DISCLAIMER)

# ==================================================== Model Performance ====
elif page == "Model Performance":
    st.title("Model performance")
    st.caption(
        f"All metrics computed on the same held-out test set: "
        f"{meta['n_test']:,} records (20% stratified split, seed "
        f"{meta['random_seed']}). Positive class = phishing. Inference time: "
        f"mean of {meta['timing_conditions']['n_repeats']} repeated predictions "
        f"over a {meta['timing_conditions']['batch_size']}-record batch, model "
        "already loaded (prediction time only)."
    )

    table = get_results_table()
    st.dataframe(table, width="stretch", hide_index=True)

    st.markdown(
        "Accuracy alone would be misleading if classes were strongly imbalanced; "
        f"here the split is {ds['n_phishing']:,} phishing vs {ds['n_legitimate']:,} "
        "legitimate (≈43/57), so precision, recall, F1 and ROC-AUC for the "
        "phishing class are reported alongside it."
    )

    st.subheader("Model comparison (full feature set)")
    show_figure("model_metric_comparison.png")

    st.subheader("Full vs reduced feature set")
    fs = meta["feature_selection"]
    st.markdown(
        f"Reduced set: top {fs['top_k']} features by Random Forest importance "
        "computed on **training data only**. Predeclared acceptance threshold: "
        f"F1 drop < {fs['predeclared_max_f1_drop']}."
    )
    checks = pd.DataFrame(fs["acceptance_checks"]).T
    st.dataframe(checks, width="stretch")
    show_figure("full_vs_reduced.png")

    st.subheader("Confusion matrices")
    show_figure("confusion_matrices.png")

# ========================================================= URL Analysis ====
elif page == "URL Analysis":
    st.title("URL analysis")
    st.warning(DISCLAIMER)

    tab_url, tab_csv = st.tabs(["Raw URL (lexical model)", "CSV feature row (full model)"])

    with tab_url:
        st.markdown(
            """
This mode uses the **URL-string model**: a Random Forest trained on 15 lexical
features computed from the URL text alone (length, digits, subdomains, HTTPS,
suspicious tokens, ...). It **cannot see webpage content** - page structure,
scripts, favicons or redirects - which the stronger tabular models rely on, so
treat its output as a lexical screening signal only. No network request is made
to the URL you enter.
            """
        )
        url = st.text_input("URL to analyze", placeholder="https://example.com/login")
        if url:
            try:
                result = predict_url(url, artifacts)
            except URLValidationError as exc:
                st.error(f"Invalid URL: {exc}")
            else:
                proba = result["proba_phishing"]
                verdict = result["predicted_class"]
                c1, c2 = st.columns(2)
                if verdict == "phishing":
                    c1.error(f"Predicted: **PHISHING**")
                else:
                    c1.success(f"Predicted: **LEGITIMATE**")
                c2.metric("Model probability of phishing", f"{proba:.1%}")
                if result["uncertain"]:
                    st.warning(
                        "The model probability is close to 50%, so this "
                        "prediction is **uncertain**. Do not rely on it."
                    )

                st.subheader("Extracted lexical features (model input)")
                feats = pd.DataFrame(
                    {"feature": list(result["features"].keys()),
                     "value": [round(v, 4) for v in result["features"].values()]}
                )
                st.dataframe(feats, width="stretch", hide_index=True)

                from src.explainability import local_explanation
                contrib = local_explanation(
                    artifacts["url_model"],
                    pd.DataFrame([result["features"]])[FEATURE_ORDER],
                )
                if contrib is not None:
                    st.subheader("Local SHAP attribution (top 8)")
                    st.caption(
                        "Positive values push the model toward *phishing*, "
                        "negative toward *legitimate*. This is model "
                        "attribution, not a causal explanation."
                    )
                    top8 = contrib.head(8).rename("SHAP value").to_frame()
                    st.bar_chart(top8)

    with tab_csv:
        st.markdown(
            f"""
This mode classifies a **dataset-compatible feature record** (the
{len(meta['full_feature_columns'])}-column schema used in training, including
webpage-derived features) with the full-feature Random Forest. It does **not**
analyze arbitrary URLs. Upload a CSV with a header row matching the training
schema; extra columns are ignored, missing columns are reported as errors -
values are never fabricated.
            """
        )
        with st.expander("Required columns"):
            st.code(", ".join(meta["full_feature_columns"]), language=None)
        uploaded = st.file_uploader("CSV file with one or more feature rows", type="csv")
        if uploaded is not None:
            try:
                df_in = pd.read_csv(uploaded)
            except Exception as exc:  # malformed CSV
                st.error(f"Could not parse CSV: {exc}")
            else:
                st.write(f"Loaded {len(df_in)} row(s).")
                n_show = min(len(df_in), 20)
                try:
                    rows = []
                    for i in range(n_show):
                        r = predict_feature_row(df_in.iloc[[i]], artifacts)
                        rows.append({
                            "row": i,
                            "prediction": r["predicted_class"],
                            "proba_phishing": round(r["proba_phishing"], 4),
                            "uncertain": r["uncertain"],
                        })
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                    if len(df_in) > n_show:
                        st.caption(f"Showing the first {n_show} rows only.")
                except ValueError as exc:
                    st.error(str(exc))

# ======================================================== Explainability ====
elif page == "Explainability":
    st.title("Explainability")
    st.info(
        "SHAP values describe how the **trained model** attributes predictions "
        "to features under SHAP's assumptions. They are **not causal claims** "
        "about why a URL is malicious in the real world - e.g. the model may "
        "use `IsHTTPS` because of how this dataset was collected, not because "
        "HTTP causes phishing."
    )

    st.subheader("Global feature importance (Random Forest, training data)")
    show_figure("feature_importance.png")

    st.subheader("SHAP summary (reduced Random Forest, test sample)")
    expl = meta.get("explainability", {})
    if expl:
        st.caption(
            f"Method: {expl['method']} · sample of {expl['sample_size']:,} "
            "test records."
        )
    show_figure("shap_summary.png")

    st.subheader("What the most influential features mean")
    st.markdown(
        """
| Feature | Definition | Typical pattern learned by the model |
|---|---|---|
| `NoOfExternalRef` | Number of external references in the page HTML | Legitimate pages tend to reference many external resources |
| `LineOfCode` | Lines of code in the fetched webpage | Very small pages are more often phishing kits |
| `NoOfImage` / `NoOfCSS` / `NoOfJS` | Counts of images, stylesheets, scripts | Rich, asset-heavy pages skew legitimate |
| `NoOfSelfRef` | Links pointing back to the same site | Legitimate sites self-reference heavily |
| `HasSocialNet` | Page links to social-network profiles | Common on legitimate sites, rare in kits |
| `HasCopyrightInfo` | Page contains copyright text | Same pattern as above |
| `IsHTTPS` | URL scheme is https | In this dataset most legitimate records use HTTPS |
| `NoOfOtherSpecialCharsInURL` | Special characters in the URL | More special characters skews phishing |

These are **model attributions on this dataset**. An attacker can copy assets,
add copyright lines, or obtain TLS certificates, so none of these signals is a
robust causal indicator on its own.
        """
    )
