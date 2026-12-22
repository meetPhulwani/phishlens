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
    "PhishLens predictions come strictly from offline lexical, structural, and character n-gram "
    "patterns. No network requests, DNS queries, or webpage fetches are ever made. "
    "A prediction of 'Likely legitimate' does not guarantee safety: newly deployed attacks "
    "or compromised accounts may mimic legitimate URL structures. Never treat a prediction as an absolute guarantee."
)


def _get_artifacts_mtime() -> float:
    try:
        p = PROJECT_ROOT / "models" / "metadata.json"
        return p.stat().st_mtime if p.exists() else 0.0
    except Exception:
        return 0.0


@st.cache_resource
def get_artifacts(mtime: float):
    load_artifacts.cache_clear()
    return load_artifacts()


@st.cache_data
def get_results_table() -> pd.DataFrame:
    config = load_config()
    path = PROJECT_ROOT / config["paths"]["results_dir"] / "model_comparison.csv"
    return pd.read_csv(path)


@st.cache_data
def get_url_comparison_table() -> pd.DataFrame | None:
    config = load_config()
    path = PROJECT_ROOT / config["paths"]["results_dir"] / "url_model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def get_external_validation_report() -> dict | None:
    config = load_config()
    path = PROJECT_ROOT / config["paths"]["results_dir"] / "external_validation_report.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def figure(name: str) -> Path | None:
    config = load_config()
    path = PROJECT_ROOT / config["paths"]["figures_dir"] / name
    return path if path.exists() else None


def show_figure(name: str, caption: str | None = None):
    path = figure(name)
    if path:
        st.image(str(path), caption=caption, use_column_width=True)
    else:
        st.info(f"Figure `{name}` not found - run `python -m src.train`.")


# ----------------------------------------------------------------------------
try:
    artifacts = get_artifacts(_get_artifacts_mtime())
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
split_info = meta.get("split_method", "Domain-aware split")
st.sidebar.caption(
    f"Version: {meta.get('model_version', '2.0.0')} · {split_info}\n\n"
    f"Trained: {meta['created_utc'][:10]} · Seed: {meta['random_seed']}\n\n"
    f"In-distribution test: {meta['n_test']:,} records\n\n"
    f"External validation: {meta.get('external_validation', {}).get('dataset_size', 70)} records"
)

if st.sidebar.button("🔄 Reload Models & Cache", use_container_width=True):
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()

# ============================================================== Overview ====
if page == "Overview":
    st.title("🔎 PhishLens")
    st.subheader("Explainable and lightweight phishing detection: Tabular vs URL-string models")

    st.markdown(
        """
**Research focus:** *How do lightweight URL-only models generalize compared to rich webpage-feature tabular models, and what trade-offs emerge when evaluating against out-of-distribution external benchmarks?*

PhishLens is a rigorous experimental evaluation comparing:
1. **48-feature tabular models** (Decision Tree, Logistic Regression, Random Forest) trained on the UCI **PhiUSIIL** dataset using webpage content (HTML references, scripts, CSS, line counts).
2. **Reduced 10-feature models** derived via training-data-only feature selection.
3. **URL-only models** operating strictly offline on raw URL text (Character n-gram TF-IDF + Calibrated Logistic Regression and 37 enriched lexical/PSL features).
4. **Domain-aware splitting** ensuring zero domain leakage between training and held-out test sets.
5. **External generalization testing** against confirmed real-world phishing and legitimate domains (e.g. GitHub, Google, OpenAI).
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset records (URL deduplicated)", f"{ds['n_rows']:,}")
    c2.metric("Eligible tabular features", ds["n_eligible_features"])
    c3.metric("Phishing records", f"{ds['n_phishing']:,}")
    c4.metric("Legitimate records", f"{ds['n_legitimate']:,}")

    st.markdown(
        f"""
### Methodology & Scientific Integrity

- **Evaluation methodology:** Evaluation uses a **domain-aware split** (`GroupShuffleSplit` on the registered domain) so that URLs sharing an apex domain never appear in both train and test splits.
- **In-distribution qualification:** Tabular models achieve near-perfect performance on the in-distribution PhiUSIIL test set (>0.99 F1), but **this must not be confused with real-world security**. In PhiUSIIL, legitimate samples consist almost exclusively of root homepages (`https://www.`), which creates superficial classification shortcuts.
- **Offline security boundary:** PhishLens intentionally makes **zero network requests** during URL screening. Webpage features are only available in CSV batch mode when pages have already been collected.
        """
    )
    show_figure("class_distribution.png")
    st.warning(DISCLAIMER)

# ==================================================== Model Performance ====
elif page == "Model Performance":
    st.title("Model Performance & Generalization Benchmarks")
    st.caption(
        f"In-distribution metrics evaluated on {meta['n_test']:,} records ({split_info}, test size={meta['test_size']}). "
        "Positive class = phishing. External validation evaluated on independent confirmed URLs."
    )

    tab_tab, tab_url, tab_ext = st.tabs([
        "Tabular Models (PhiUSIIL features)",
        "URL-Only Models Comparison",
        "External Generalization Report",
    ])

    with tab_tab:
        st.subheader("Tabular Dataset Models (Full 48 features vs Reduced 10 features)")
        st.markdown(
            "These models operate on the precomputed feature schema of the PhiUSIIL dataset, which incorporates "
            "webpage-derived attributes (`LineOfCode`, `NoOfExternalRef`, `HasSocialNet`, etc.)."
        )
        table = get_results_table()
        st.dataframe(table, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Metric Comparison")
            show_figure("model_metric_comparison.png")
        with c2:
            st.subheader("Full vs Reduced Features")
            show_figure("full_vs_reduced.png")

        fs = meta["feature_selection"]
        st.markdown(
            f"**Reduced set:** top {fs['top_k']} features by Random Forest importance "
            f"computed on **training data only**. Predeclared acceptance threshold: "
            f"F1 drop < {fs['predeclared_max_f1_drop']}."
        )
        checks = pd.DataFrame(fs["acceptance_checks"]).T
        st.dataframe(checks, use_container_width=True)

    with tab_url:
        st.subheader("URL-Only Model Architecture Comparison")
        st.markdown(
            "Comparison of models trained solely on URL strings (no webpage content):"
            "\n1. **Char n-gram + Calibrated LR (Primary)**: Character 3–5-gram TF-IDF with Platt sigmoid probability calibration."
            "\n2. **Word/Token n-gram LR**: Delimited token n-gram TF-IDF with Logistic Regression."
            "\n3. **Lexical Random Forest**: 37 enriched lexical, Public Suffix List, and brand mismatch features."
        )
        url_table = get_url_comparison_table()
        if url_table is not None:
            st.dataframe(url_table, use_container_width=True, hide_index=True)

        st.subheader("Precision-Recall Curves (Test Set)")
        st.caption("Precision and recall for the phishing class across decision thresholds.")
        show_figure("precision_recall_curves.png")

        st.subheader("Test Set Confusion Matrices")
        show_figure("confusion_matrices.png")

    with tab_ext:
        st.subheader("External Generalization Benchmark Report")
        st.markdown(
            """
**Why external validation is necessary:**
In-distribution test performance (often >99%) can be misleading due to dataset-specific collection artifacts
(such as all legitimate URLs in PhiUSIIL starting with `https://www.` and having zero path characters).
An external benchmark consisting of known legitimate top domains (Google, GitHub, Microsoft, OpenAI, Wikipedia, Python, etc.)
and active phishing attacks provides an authentic test of generalization.
            """
        )
        ext_rep = get_external_validation_report()
        if ext_rep:
            c1, c2 = st.columns(2)
            c1.metric("External Benchmark Records", ext_rep.get("dataset_size", 70))
            char_ext = ext_rep.get("char_ngram_model", {})
            c2.metric("Primary URL Model Accuracy", f"{char_ext.get('accuracy', 0):.1%}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Precision (Phishing)", f"{char_ext.get('precision', 0):.1%}")
            c2.metric("Recall (Phishing)", f"{char_ext.get('recall', 0):.1%}")
            c3.metric("False-Positive Rate (FPR)", f"{char_ext.get('fpr', 0):.1%}")
            c4.metric("False-Negative Rate (FNR)", f"{char_ext.get('fnr', 0):.1%}")

            st.subheader("External Performance Breakdown by URL Category")
            cat_data = []
            for cat, details in char_ext.get("results_by_category", {}).items():
                cat_data.append({
                    "Category": cat,
                    "Count": details["total"],
                    "Binary Accuracy": f"{details['accuracy']:.1%}",
                    "Mean Phish Proba": f"{details['mean_proba_phishing']:.3f}",
                    "Outcome Tiers": str(details["tier_counts"]),
                })
            st.dataframe(pd.DataFrame(cat_data), use_container_width=True, hide_index=True)

# ========================================================= URL Analysis ====
elif page == "URL Analysis":
    st.title("URL Analysis (Offline Screening)")
    st.warning(DISCLAIMER)

    tab_url, tab_csv = st.tabs(["Raw URL (URL-only model)", "CSV Feature Row (Tabular model)"])

    with tab_url:
        st.markdown(
            """
This analysis uses the **offline URL-only model** (Character n-gram TF-IDF + Calibrated Logistic Regression
augmented with 37 lexical/PSL features and transparent trusted-domain signals).
It **does not fetch the webpage or make DNS queries**, ensuring safe and instantaneous screening.
            """
        )

        col_input, col_mode = st.columns([3, 1])
        with col_input:
            url = st.text_input("URL to analyze", placeholder="https://github.com/torvalds/linux")
        with col_mode:
            mode = st.selectbox(
                "Operating mode",
                ["Balanced", "Low False-Positive", "High Recall"],
                help="Balanced: standard threshold. Low False-Positive: prioritizes avoiding false alarms on legitimate sites. High Recall: stricter threshold to catch borderline phishing.",
            )

        mode_map = {
            "Balanced": "balanced",
            "Low False-Positive": "low_false_positive",
            "High Recall": "high_recall",
        }

        if url:
            try:
                result = predict_url(url, artifacts, mode=mode_map[mode])
            except URLValidationError as exc:
                st.error(f"Invalid URL: {exc}")
            else:
                proba = result["proba_phishing"]
                tier = result["verdict_tier"]
                verdict_text = result["verdict_text"]
                conf = result["confidence"]

                # 1. Main 3-tier verdict banner
                if tier == "likely_legitimate":
                    st.success(f"### Verdict: {verdict_text}")
                elif tier == "likely_phishing":
                    st.error(f"### Verdict: {verdict_text}")
                else:
                    st.warning(f"### Verdict: {verdict_text}")

                # Metrics row
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Calibrated Phishing Probability", f"{proba:.1%}")
                m2.metric("Prediction Confidence", f"{conf:.1%}")
                m3.metric("Operating Mode", mode)
                m4.metric("Decision Threshold", f"{result['thresholds']['decision']:.2f}")

                # 2. Out-of-Distribution Warning
                ood = result.get("ood", {})
                if ood.get("is_ood"):
                    st.error(f"⚠️ **Out-of-Distribution Alert:** {ood['warning']}")
                    st.caption(f"Reasons: {'; '.join(ood.get('reasons', []))} (n-gram coverage: {ood.get('ngram_coverage', 0):.1%})")

                # 3. Transparent Offline Guarantee Notice
                st.info(f"🔒 **Offline Guarantee:** {result['statement']}")

                # 4. Structured Details Tabs
                d_sec1, d_sec2, d_sec3, d_sec4 = st.tabs([
                    "Decision & Trusted Signal",
                    "Extracted Features (37)",
                    "URL Components",
                    "Model Explanation",
                ])

                with d_sec1:
                    st.subheader("Transparent Evaluation Signals")
                    ts = result.get("trusted_domain_signal", {})
                    col_t1, col_t2 = st.columns(2)
                    with col_t1:
                        st.markdown("**Machine Learning Model Output:**")
                        st.write(f"- Primary Model: `{result['model']}`")
                        st.write(f"- Raw Model Score: `{result.get('ml_raw_proba', proba):.4f}`")
                        st.write(f"- Calibrated Probability: `{proba:.4f}`")
                        st.write(f"- Uncertainty: `{'Yes (borderline)' if result['uncertain'] else 'No'}`")
                    with col_t2:
                        st.markdown("**Domain & Reputation Signal:**")
                        st.write(f"- Status: `{ts.get('status', 'unrecognized')}`")
                        if ts.get("organization"):
                            st.write(f"- Organization: **{ts['organization']}**")
                        st.write(f"- Details: {ts.get('signal_text', 'No signal')}")

                    if ts.get("has_suspicious_patterns_on_trusted"):
                        st.error("⚠️ Notice: A known domain does not guarantee safety. Suspicious redirect or parameter patterns were detected.")

                with d_sec2:
                    st.subheader("Extracted Lexical and Structural Features (37)")
                    st.caption("All features computed entirely from the URL string without network access.")
                    feats = pd.DataFrame(
                        {
                            "Feature": list(result["features"].keys()),
                            "Value": [round(v, 4) if isinstance(v, float) else v for v in result["features"].values()],
                        }
                    )
                    st.dataframe(feats, use_container_width=True, hide_index=True)

                with d_sec3:
                    st.subheader("URL Component Breakdown")
                    comp = result.get("components", {})
                    c_df = pd.DataFrame([
                        {"Component": k, "Extracted Value": v} for k, v in comp.items()
                    ])
                    st.dataframe(c_df, use_container_width=True, hide_index=True)

                with d_sec4:
                    st.subheader("Attribution & Contributing Patterns")
                    f_dict = result["features"]
                    key_indicators = []
                    if f_dict.get("is_https") == 0:
                        key_indicators.append("Unencrypted HTTP scheme")
                    if f_dict.get("has_suspicious_token") == 1:
                        key_indicators.append("Contains sensitive authentication keywords (login, verify, secure, etc.)")
                    if f_dict.get("brand_domain_mismatch") == 1:
                        key_indicators.append("Brand mismatch: targeted brand appears in subdomain or path while registered domain differs")
                    if f_dict.get("has_redirect_keyword") == 1:
                        key_indicators.append("Open-redirect pattern detected in path or query parameters")
                    if f_dict.get("is_ip_host") == 1:
                        key_indicators.append("Hostname is an explicit IP address rather than a domain name")
                    if f_dict.get("has_punycode") == 1 or f_dict.get("has_homoglyphs") == 1:
                        key_indicators.append("Punycode / Homoglyph look-alike characters detected in hostname")
                    if f_dict.get("is_suspicious_tld") == 1:
                        key_indicators.append("High-abuse top-level domain extension")

                    if key_indicators:
                        st.markdown("**Notable high-risk indicators found:**")
                        for ind in key_indicators:
                            st.write(f"- ⚠️ {ind}")
                    else:
                        st.write("No anomalous risk indicators triggered. Standard character n-gram distribution matches legitimate navigation patterns.")

    with tab_csv:
        st.markdown(
            f"""
### CSV Tabular Analysis (48-Feature Webpage Model)

This mode evaluates **precomputed dataset feature records** using the full {len(meta['full_feature_columns'])}-feature
Random Forest model trained on the PhiUSIIL schema.

> **Important Boundary Clarification:**
> A raw URL **cannot** produce these webpage-derived features (such as `LineOfCode`, `NoOfExternalRef`, `HasFavicon`, `Robots`)
> without executing live network requests to download and parse the remote page. Because PhishLens is strictly offline,
> arbitrary URLs cannot be evaluated here. Upload a precomputed CSV containing the required schema.
            """
        )
        with st.expander("Required CSV Columns (48)"):
            st.code(", ".join(meta["full_feature_columns"]), language=None)

        uploaded = st.file_uploader("CSV file with dataset-schema feature rows", type="csv")
        if uploaded is not None:
            try:
                df_in = pd.read_csv(uploaded)
            except Exception as exc:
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
                            "verdict": r["verdict_text"],
                            "proba_phishing": round(r["proba_phishing"], 4),
                            "confidence": f"{r['confidence']:.1%}",
                            "uncertain": r["uncertain"],
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    if len(df_in) > n_show:
                        st.caption(f"Showing first {n_show} rows.")
                except ValueError as exc:
                    st.error(str(exc))

# ======================================================== Explainability ====
elif page == "Explainability":
    st.title("Explainability & Attribution")
    st.info(
        "SHAP values describe how the **trained model** attributes predictions "
        "to features under SHAP's assumptions. They reflect patterns present in the training dataset, "
        "not immutable causal rules of real-world cybersecurity."
    )

    st.subheader("Global Feature Importance (Random Forest, Training Data)")
    show_figure("feature_importance.png")

    st.subheader("SHAP Summary (Reduced Random Forest, Test Sample)")
    expl = meta.get("explainability", {})
    if expl:
        st.caption(
            f"Method: {expl.get('method', 'TreeExplainer')} · Sample size: {expl.get('sample_size', 2000):,} test records."
        )
    show_figure("shap_summary.png")

    st.subheader("Key Feature Interpretations & Dataset Context")
    st.markdown(
        """
| Feature | Definition | Learned Behavior in PhiUSIIL | Real-World Context & Limitations |
|---|---|---|---|
| `NoOfExternalRef` | External links in page HTML | Legitimate sites reference many external resources | Attackers can copy genuine page templates with all external links intact |
| `LineOfCode` | Lines of code in HTML | Phishing kits are often small and minimalist | Rich phishing frameworks now bundle extensive client-side JavaScript |
| `NoOfImage` / `NoOfCSS` / `NoOfJS` | Asset counts | High asset density correlates with legitimacy in PhiUSIIL | Can easily be spoofed by copying complete landing pages |
| `HasSocialNet` / `HasCopyrightInfo` | Presence of social links or copyright notice | Prevalent on legitimate sites | Phishers routinely copy footer social links and copyright notices |
| `IsHTTPS` | URL scheme is https | In PhiUSIIL, legitimate samples use HTTPS | Free automated certificates (Let's Encrypt) mean >80% of modern phishing uses HTTPS |
| `brand_domain_mismatch` | Brand keyword in subdomain/path while domain differs | Strong indicator of credential harvesting | High precision indicator for targeting high-profile services |

These are **model attributions on this dataset**. Modern adversaries continually adapt,
so offline lexical analysis must be treated as a fast, privacy-preserving screening filter rather than an infallible guarantee.
        """
    )
