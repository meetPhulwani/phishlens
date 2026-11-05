"""PhishLens Streamlit dashboard.

Launch with:  streamlit run app.py
Requires trained artifacts (run `python -m src.train` first).
"""

from __future__ import annotations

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

st.set_page_config(
    page_title="PhishLens",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

DISCLAIMER = (
    "Predictions come from patterns learned on the PhiUSIIL dataset, not from "
    "live threat intelligence. A URL labelled legitimate may still be malicious."
)

NAV = {
    "Overview": "Overview",
    "Model Performance": "Performance",
    "URL Analysis": "Analyze URL",
    "Explainability": "Explainability",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: "Source Sans 3", "Segoe UI", sans-serif;
}

.stApp { background: #0B1418; }
[data-testid="stSidebar"] {
    background: #081014;
}
[data-testid="stSidebar"] * { color: #E7EEF2 !important; }
[data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] p {
    color: #93A4AD !important;
}
[data-testid="stSidebar"] hr { border-color: #1E333B; }

.hero {
    background: linear-gradient(135deg, #10242B 0%, #115E59 68%, #0F766E 100%);
    color: #fff;
    padding: 1.6rem 1.8rem 1.4rem 1.8rem;
    border-radius: 18px;
    margin-bottom: 1.2rem;
    border: 1px solid #1F4A4A;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28);
}
.hero h1 {
    font-size: 2.05rem;
    margin: 0 0 0.25rem 0;
    letter-spacing: -0.03em;
    color: #fff;
}
.hero p { margin: 0.2rem 0 0 0; color: #C5EDE6; font-size: 1.05rem; }
.hero .eyebrow {
    text-transform: uppercase;
    letter-spacing: 0.14em;
    font-size: 0.74rem;
    font-weight: 700;
    color: #5EEAD4;
    margin-bottom: 0.35rem;
}

.card {
    background: #132026;
    border: 1px solid #243940;
    border-radius: 16px;
    padding: 1.15rem 1.25rem 1.05rem 1.25rem;
    margin-bottom: 1rem;
}
.stat {
    background: #132026;
    border: 1px solid #243940;
    border-radius: 16px;
    padding: 1rem 1.1rem;
}
.stat .label {
    color: #93A4AD;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.stat .value {
    color: #F3FAFC;
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    margin-top: 0.15rem;
}

.verdict {
    border-radius: 16px;
    padding: 1.15rem 1.3rem;
    color: #fff;
    min-height: 92px;
}
.verdict.ok { background: linear-gradient(135deg, #0F766E, #14B8A6); }
.verdict.bad { background: linear-gradient(135deg, #9F1239, #E11D48); }
.verdict .kicker {
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    opacity: 0.85;
    font-weight: 700;
}
.verdict .big {
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    margin-top: 0.15rem;
}

.note {
    background: #11332F;
    border: 1px solid #1F6B63;
    color: #99F6E4;
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    font-size: 0.95rem;
}
.warn {
    background: #3A2614;
    border: 1px solid #854D0E;
    color: #FDE68A;
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    font-size: 0.95rem;
}

.stButton > button {
    border-radius: 10px;
    height: 2.7rem;
    font-weight: 650;
}
div[data-testid="stMetric"] {
    background: #132026;
    border: 1px solid #243940;
    border-radius: 16px;
    padding: 0.75rem 1rem;
}
img {
    border-radius: 12px;
    border: 1px solid #243940;
}
</style>
"""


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
        st.info(f"Figure `{name}` not found — run `python -m src.train`.")


def inject_style():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, eyebrow: str = "PhishLens"):
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">{eyebrow}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def stat_card(label: str, value: str):
    st.markdown(
        f'<div class="stat"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
inject_style()

try:
    artifacts = get_artifacts()
except ArtifactsMissingError as exc:
    st.error(str(exc))
    st.stop()

meta = artifacts["metadata"]
ds = meta["dataset"]

with st.sidebar:
    st.markdown("### 🔎 PhishLens")
    st.caption("Explainable phishing URL detection")
    page = st.radio(
        "Go to",
        list(NAV.keys()),
        format_func=lambda key: NAV[key],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption(
        f"Trained {meta['created_utc'][:10]}  ·  seed {meta['random_seed']}"
    )
    st.caption(f"Held-out test set  ·  {meta['n_test']:,} records")

# ============================================================== Overview ====
if page == "Overview":
    hero(
        "Explainable phishing URL detection",
        "A lightweight comparison of classical models on the UCI PhiUSIIL dataset.",
    )

    a, b, c, d = st.columns(4)
    with a:
        stat_card("Records after URL dedup", f"{ds['n_rows']:,}")
    with b:
        stat_card("Eligible features", str(ds["n_eligible_features"]))
    with c:
        stat_card("Phishing records", f"{ds['n_phishing']:,}")
    with d:
        stat_card("Legitimate records", f"{ds['n_legitimate']:,}")

    st.write("")
    left, right = st.columns((1.15, 0.85), gap="large")
    with left:
        st.markdown("#### Research question")
        st.markdown(
            "How much can the feature set be reduced in phishing URL "
            "classification while preserving detection performance, and what "
            "trade-offs emerge between accuracy, speed, and interpretability?"
        )
        st.markdown(
            "PhishLens is a **reproducible experiment**, not a new algorithm. "
            "It trains Logistic Regression, a Decision Tree, and a Random Forest "
            "on 48 features and again on a 10-feature subset chosen from "
            "**training data only**, then explains the Random Forest with SHAP."
        )
        st.markdown(
            f"**Dataset.** [UCI PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) "
            f"— 235,795 raw records, {ds['n_rows']:,} after removing duplicate URLs. "
            "Raw `label` uses 1 = legitimate and 0 = phishing; we invert it so "
            "**phishing is the positive class** in every metric."
        )
    with right:
        show_figure("class_distribution.png", "Class balance after URL deduplication")

    st.markdown("#### What was left out of training")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            f"**Identifiers:** `{'`, `'.join(ds['excluded_identifiers'])}`"
        )
        st.caption("Free-text / ID columns are not model inputs.")
    with c2:
        st.markdown(
            f"**Leakage:** `{'`, `'.join(ds['excluded_leakage'])}`"
        )
        st.caption(
            "`URLSimilarityIndex` is exactly 100 for every legitimate record. "
            "`TLDLegitimateProb` is a target encoding built on the full dataset."
        )

    st.markdown(
        f'<div class="warn">{DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

# ==================================================== Model Performance ====
elif page == "Model Performance":
    hero(
        "Model performance",
        f"Same held-out test set of {meta['n_test']:,} records · 80/20 split · seed {meta['random_seed']}.",
        "Experiment results",
    )

    table = get_results_table()
    best = table.loc[table["f1"].idxmax()]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best F1", f"{best['f1']:.4f}", best["model"])
    k2.metric("Best accuracy", f"{table['accuracy'].max():.4f}")
    k3.metric("Fastest inference", f"{table['inference_ms_per_1k'].min():.2f} ms / 1k")
    k4.metric("Positive class", "phishing")

    st.markdown("#### Comparison table")
    st.caption(
        "Precision, recall and F1 refer to phishing. Inference time is the mean "
        f"of {meta['timing_conditions']['n_repeats']} repeats over a "
        f"{meta['timing_conditions']['batch_size']}-record batch, model already loaded."
    )
    st.dataframe(table, width="stretch", hide_index=True)

    st.caption(
        f"Classes are {ds['n_phishing']:,} phishing vs {ds['n_legitimate']:,} "
        "legitimate (≈43/57), so accuracy alone would hide misses on phishing."
    )

    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown("#### Full feature set")
        show_figure("model_metric_comparison.png")
    with g2:
        st.markdown("#### Full vs reduced features")
        fs = meta["feature_selection"]
        st.caption(
            f"Top {fs['top_k']} features from training-only Random Forest "
            f"importance. Predeclared pass mark: F1 drop < {fs['predeclared_max_f1_drop']}."
        )
        checks = pd.DataFrame(fs["acceptance_checks"]).T
        st.dataframe(checks, width="stretch")
        show_figure("full_vs_reduced.png")

    st.markdown("#### Confusion matrices")
    show_figure("confusion_matrices.png")

# ========================================================= URL Analysis ====
elif page == "URL Analysis":
    hero(
        "Analyze a URL",
        "Lexical screening from the URL text only. The app never visits the site.",
        "Live demo",
    )
    st.markdown(f'<div class="warn">{DISCLAIMER}</div>', unsafe_allow_html=True)
    st.write("")

    tab_url, tab_csv = st.tabs(["Paste a URL", "Upload a feature CSV"])

    with tab_url:
        st.markdown(
            "This mode uses the **URL-string model**: 15 features computed from "
            "the address itself (length, digits, HTTPS, suspicious words, …). "
            "It cannot see page content, scripts or redirects."
        )
        col_in, col_btn = st.columns((4, 1), vertical_alignment="bottom")
        url = col_in.text_input(
            "Website address",
            placeholder="https://www.example.com",
            label_visibility="collapsed",
        )
        analyze = col_btn.button("Analyze", type="primary", width="stretch")

        if analyze and url:
            try:
                st.session_state["url_result"] = predict_url(url, artifacts)
                st.session_state["url_error"] = None
            except URLValidationError as exc:
                st.session_state["url_result"] = None
                st.session_state["url_error"] = (
                    f"Could not analyze this URL: {exc}. "
                    "Try a full address such as https://www.example.com"
                )
            except Exception as exc:  # keep the page usable
                st.session_state["url_result"] = None
                st.session_state["url_error"] = f"The analyzer could not finish: {exc}"

        if st.session_state.get("url_error"):
            st.markdown(
                f'<div class="warn">{st.session_state["url_error"]}</div>',
                unsafe_allow_html=True,
            )

        result = st.session_state.get("url_result")
        if result:
            proba = result["proba_phishing"]
            verdict = result["predicted_class"]
            kind = "bad" if verdict == "phishing" else "ok"
            label = "PHISHING" if verdict == "phishing" else "LEGITIMATE"
            v1, v2 = st.columns((1.2, 0.8), gap="large")
            with v1:
                st.markdown(
                    f'<div class="verdict {kind}"><div class="kicker">Prediction</div>'
                    f'<div class="big">{label}</div></div>',
                    unsafe_allow_html=True,
                )
            v2.metric("Probability of phishing", f"{proba:.1%}")
            if result.get("note"):
                st.markdown(f'<div class="note">{result["note"]}</div>', unsafe_allow_html=True)
            if result["uncertain"]:
                st.markdown(
                    '<div class="warn">The score is close to 50%, so this '
                    "prediction is uncertain.</div>",
                    unsafe_allow_html=True,
                )
            st.caption(
                "Lexical screening only. The model never visits the site, and "
                "a legitimate label is not a safety guarantee."
            )

            fcol, scol = st.columns(2, gap="large")
            with fcol:
                st.markdown("#### Features the model used")
                feats = pd.DataFrame(
                    {
                        "feature": list(result["features"].keys()),
                        "value": [round(v, 4) for v in result["features"].values()],
                    }
                )
                st.dataframe(feats, width="stretch", hide_index=True, height=420)
            with scol:
                from src.explainability import local_explanation

                contrib = local_explanation(
                    artifacts["url_model"],
                    pd.DataFrame([result["features"]])[FEATURE_ORDER],
                )
                if contrib is not None:
                    st.markdown("#### Why the model leaned this way")
                    st.caption(
                        "Positive SHAP values push toward phishing, negative "
                        "toward legitimate. This is attribution, not a cause."
                    )
                    top8 = contrib.head(8).rename("SHAP value").to_frame()
                    st.bar_chart(top8, color="#0F766E")

    with tab_csv:
        st.markdown(
            f"Upload a CSV that matches the **{len(meta['full_feature_columns'])}-column** "
            "training schema. This classifies dataset-style feature rows, not raw URLs. "
            "Missing columns are reported; values are never invented."
        )
        with st.expander("Required columns"):
            st.code(", ".join(meta["full_feature_columns"]), language=None)
        uploaded = st.file_uploader("CSV with one or more feature rows", type="csv")
        if uploaded is not None:
            try:
                df_in = pd.read_csv(uploaded)
            except Exception as exc:
                st.warning(f"Could not parse CSV: {exc}")
            else:
                st.caption(f"Loaded {len(df_in)} row(s).")
                n_show = min(len(df_in), 20)
                try:
                    rows = []
                    for i in range(n_show):
                        r = predict_feature_row(df_in.iloc[[i]], artifacts)
                        rows.append(
                            {
                                "row": i,
                                "prediction": r["predicted_class"],
                                "proba_phishing": round(r["proba_phishing"], 4),
                                "uncertain": r["uncertain"],
                            }
                        )
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                    if len(df_in) > n_show:
                        st.caption(f"Showing the first {n_show} rows only.")
                except ValueError as exc:
                    st.warning(str(exc))

# ======================================================== Explainability ====
elif page == "Explainability":
    hero(
        "What the model pays attention to",
        "SHAP explains model attribution on this dataset — not why a URL is malicious in the real world.",
        "Interpretability",
    )
    st.markdown(
        f'<div class="note">A feature can look important because of how the '
        f"dataset was collected. HTTPS, for example, is common among the "
        f"legitimate rows here; that is not the same as HTTPS causing safety.</div>",
        unsafe_allow_html=True,
    )

    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown("#### Global importance")
        st.caption("Random Forest impurity ranking, training data only.")
        show_figure("feature_importance.png")
    with g2:
        st.markdown("#### SHAP summary")
        expl = meta.get("explainability", {})
        if expl:
            st.caption(
                f"{expl['method']} · {expl['sample_size']:,} test records"
            )
        show_figure("shap_summary.png")

    st.markdown("#### How to read the top features")
    st.markdown(
        """
| Feature | What it measures | Pattern the model learned |
|---|---|---|
| `NoOfExternalRef` | External links on the page | Legitimate pages tend to have more |
| `LineOfCode` | Size of the fetched HTML | Tiny pages more often look like kits |
| `NoOfImage` / `NoOfCSS` / `NoOfJS` | Images, styles, scripts | Richer pages skew legitimate |
| `NoOfSelfRef` | Links back to the same site | Common on real sites |
| `HasSocialNet` | Social-profile links | Common on real sites, rare in kits |
| `HasCopyrightInfo` | Copyright text present | Same pattern as above |
| `IsHTTPS` | Address starts with https | Most legitimate rows in this set use HTTPS |
| `NoOfOtherSpecialCharsInURL` | Odd characters in the URL | More special characters skew phishing |
        """
    )
    st.caption(
        "An attacker can copy assets, add a copyright line, or buy a certificate. "
        "None of these signals is a guarantee on its own."
    )
