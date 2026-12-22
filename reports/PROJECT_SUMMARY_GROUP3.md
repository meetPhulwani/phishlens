# PhishLens — Complete Project Summary (Group 3)

## Group Details
| Roll No | Group | Name of Student |
|---|---|---|
| 33 | 3 | Tanmay Maniyar |
| 39 | 3 | Niyati Motwani |
| 40 | 3 | Talha Mulani |
| 47 | 3 | Meet Phulwani |

- **GitHub Repository:** https://github.com/meetPhulwani/phishlens.git
- **Presentation File:** `reports/PhishLens_Group3_Presentation.pptx` (14 slides, widescreen 16:9)

---

## Small Abstract (Ready to Paste into Spreadsheet `TOPIC Abstact` Column)

**Short Version (matches sheet cell size):**
> **PhishLens**
> *Explainable & Lightweight Phishing URL Detection Using Machine Learning*
> Compares tabular webpage models (48 vs. 10 features) and offline URL-only models (42 lexical features + character n-gram TF-IDF) with domain-aware splitting, SHAP explainability, and calibrated 3-tier verdicts.

**Full Abstract (for Report / Literature Survey / PPT):**
> PhishLens is an explainable, lightweight phishing URL detection system that empirically evaluates the trade-off between predictive accuracy, inference latency, and interpretability on the UCI PhiUSIIL dataset (235,370 deduplicated URLs). It compares three classical classifiers (Logistic Regression, Decision Tree, and Random Forest) across a full 48-feature webpage-derived set and a train-only reduced 10-feature set, alongside strictly offline URL-only models combining 42 lexical/Public Suffix List features and a character n-gram TF-IDF + Calibrated Logistic Regression pipeline. Beyond standard random splits, PhishLens enforces domain-aware splitting (zero domain overlap), evaluates against a 70-URL external generalization benchmark, and exposes calibrated three-tier verdicts with out-of-distribution warnings through an interactive Streamlit dashboard without making any network requests.

---

## 1. Problem Statement
Phishing URLs remain a primary initial-access vector for credential theft, financial fraud, and malware distribution. Real-world detectors must balance detection accuracy against inference latency, endpoint privacy, and interpretability. Fetching live webpages exposes users to active threats and delays detection, while naive URL-only models trained on biased public datasets fail catastrophically on everyday legitimate websites.

## 2. Research Question & Hypotheses
> *How much can the feature set be reduced in phishing URL classification while preserving detection performance, and what trade-offs emerge between predictive accuracy, inference time, interpretability, and out-of-distribution generalization?*

- **H1 (Feature Reduction):** Top-10 features selected strictly on training data retain almost all predictive performance of the full 48-feature set (predeclared criterion: test F1 drop < 0.01). **Result: Passed** (max drop = 0.0029).
- **H2 (Efficiency):** Reducing 48 → 10 features lowers training and inference time. **Result: Passed** (DT training 4.9× faster, LR inference 1.6× faster).
- **H3 (Generalization & Uncertainty):** Offline URL-only models require domain-aware splitting, probability calibration, and three-tier verdicts to avoid overconfident false positives. **Result: Validated.**

## 3. Dataset & Leakage Audit
- **Source:** UCI PhiUSIIL Phishing URL Dataset (ID 967; Prasad & Chandra, 2023; CC BY 4.0)
- **Records:** 235,795 raw → **235,370** after removing 425 duplicate URLs
- **Class Balance:** 100,520 phishing (42.7%) / 134,850 legitimate (57.3%) — raw label inverted so **phishing = 1**
- **Unique Domains:** 220,086
- **Excluded Identifiers (5):** `FILENAME`, `URL`, `Domain`, `TLD`, `Title`
- **Excluded Target-Leakage Columns (2):**
  - `URLSimilarityIndex` (equals exactly 100.0 for all legitimate rows)
  - `TLDLegitimateProb` (global target encoding computed over the entire dataset)
- **Collection Bias Discovered:** **100%** of legitimate PhiUSIIL URLs start with `https://www.` and **0%** contain a path after the domain (vs. 2.4% and 28.4% for phishing).

## 4. Methodology & Architecture
1. **Domain-Aware Split:** `GroupShuffleSplit` on `Domain` (80/20, seed 42) → 188,738 train / 46,632 test (**0 domain overlap**).
2. **Mode 1 — Tabular CSV Pipeline:** Median imputation (+ StandardScaler for Logistic Regression) on 48 full or 10 train-only selected features.
3. **Mode 2 — Raw URL Offline Pipeline:**
   - URL normalization & Public Suffix List (PSL) parsing (`eTLD+1`, subdomains, path, query, fragment, port)
   - **42 enriched lexical & structural features** (15 baseline + 27 new: punycode, homoglyphs, Unicode, entropy, encodings, ports, fragments, redirects, brand mismatch across 23 brands, delimited tokens)
   - **Character n-gram TF-IDF** (`char_wb`, 3–5 grams, 20,000 max features) + **Calibrated Logistic Regression** (3-fold Platt sigmoid)
   - **Out-of-Distribution (OOD) detection** (n-gram vocabulary coverage < 60%, length/entropy/Unicode anomalies)
   - **Transparent trusted-domain supporting signal** (never overrides suspicious redirects, brand mismatches, or user-hosting platforms)
   - **Calibrated 3-tier verdicts:**
     - `0.00 – 0.30`: Likely legitimate based on URL patterns
     - `0.30 – 0.70`: Suspicious / uncertain
     - `0.70 – 1.00`: Likely phishing based on URL patterns

## 5. Results Summary

### Tabular Models (Domain-Aware Test Split: 46,632 records)
| Model | Feature Set | Accuracy | Precision | Recall | F1 | FPR | FNR | ROC-AUC | ms / 1k rec |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | Full (48) | 0.9994 | 0.9995 | 0.9991 | 0.9993 | 0.0003 | 0.0009 | 1.0000 | 1.70 |
| Decision Tree | Full (48) | 0.9991 | 0.9992 | 0.9987 | 0.9989 | 0.0006 | 0.0013 | 0.9991 | 1.26 |
| Random Forest | Full (48) | 0.9999 | 0.9999 | 0.9998 | 0.9999 | 0.0000 | 0.0002 | 1.0000 | 53.65 |
| Logistic Regression | Reduced (10) | 0.9969 | 0.9954 | 0.9974 | 0.9964 | 0.0034 | 0.0026 | 0.9999 | 1.07 |
| Decision Tree | Reduced (10) | 0.9977 | 0.9967 | 0.9979 | 0.9973 | 0.0024 | 0.0021 | 0.9978 | 2.12 |
| Random Forest | Reduced (10) | 0.9991 | 0.9991 | 0.9989 | 0.9990 | 0.0007 | 0.0011 | 0.9999 | 57.68 |

### URL-Only Models (Domain-Aware Test Split: 46,632 records)
| Model | Accuracy | Precision | Recall | F1 | FPR | FNR | ROC-AUC | Train (s) | ms / 1k rec |
|---|---|---|---|---|---|---|---|---|---|
| Char n-gram + Calibrated LR ★ | 0.9977 | 0.9998 | 0.9947 | 0.9973 | 0.0001 | 0.0053 | 0.9989 | 54.21 | 184.76 |
| Word/Token n-gram LR | 0.9959 | 0.9991 | 0.9911 | 0.9951 | 0.0006 | 0.0089 | 0.9979 | 10.19 | 26.22 |
| Lexical Random Forest (42) | 0.9981 | 0.9991 | 0.9964 | 0.9978 | 0.0006 | 0.0036 | 0.9987 | 2.84 | 50.67 |

### External Generalization Benchmark (70 URLs: 40 Legit, 30 Phishing — Raw ML Only)
| Model | Accuracy | Precision | Recall | F1 | FPR | FNR | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Char n-gram + Calibrated LR | 47.14% | 44.78% | 100.0% | 0.6186 | 92.50% | 0.00% | **1.0000** |
| Lexical Random Forest (42) | 47.14% | 44.78% | 100.0% | 0.6186 | 92.50% | 0.00% | 0.5221 |

*Key insight:* Raw Char n-gram LR maintains **perfect ranking (ROC-AUC 1.0000)** on unseen external URLs, whereas the Lexical RF drops to near-random (0.5221). The high raw FPR is due to PhiUSIIL's `https://www.` root-only collection artifact—demonstrating why in-distribution F1 (>0.99) must not be presented as real-world security performance without qualification.

## 6. Explainability (SHAP)
- **Top-10 Selected Features (train-only RF importance):** `NoOfExternalRef`, `LineOfCode`, `NoOfImage`, `NoOfSelfRef`, `NoOfJS`, `HasSocialNet`, `NoOfCSS`, `HasCopyrightInfo`, `IsHTTPS`, `NoOfOtherSpecialCharsInURL`.
- **Caveat:** SHAP values reflect model attribution on this dataset, not real-world causal guarantees (e.g., attackers routinely obtain free TLS certificates).

## 7. Dashboard & Testing
- **Streamlit Dashboard (`app.py`):** 4 pages — *Overview*, *Model Performance*, *URL Analysis*, *Explainability* (offline-only, zero network requests).
- **Automated Tests:** **55 passed** (`pytest tests -v`): `test_url_features.py` (18), `test_regression.py` (18), `test_preprocessing.py` (10), `test_prediction.py` (9).

## 8. Deployment Checklist (Streamlit Community Cloud)
Because `.gitignore` currently excludes `models/*` and `reports/results/`, Streamlit Cloud would throw `ArtifactsMissingError` unless the trained artifacts (~7.9 MB total) are committed to GitHub.

1. **Allow artifacts in `.gitignore`** (or commit them explicitly):
   - Un-ignore `models/*.joblib`, `models/metadata.json`, and `reports/results/` (keep `data/` ignored since the raw CSV is large).
2. **Sync with remote `origin/main`** (your local `main` is currently 2 commits behind `origin/main`):
   ```powershell
   git add -A
   git commit -m "PhishLens v2.0: domain-aware split, char n-gram LR, 42 features, OOD, PPT"
   git pull --rebase origin main
   git push origin main
   ```
3. **Deploy on Streamlit Community Cloud:**
   - Go to https://share.streamlit.io → **New app**
   - Repo: `meetPhulwani/phishlens` · Branch: `main` · Main file path: `app.py`
   - Click **Deploy** and paste the generated `https://*.streamlit.app` URL into the **`LINK to project`** column of the sheet.

## 9. Limitations & Future Work
- **Limitations:** Single training dataset with `https://www.` bias; no temporal split; offline mode cannot inspect compromised legitimate sites; small (70-URL) external validation set.
- **Future Work:** Multi-dataset training (PhishTank, OpenPhish, Tranco with deep legitimate paths), temporal train/test split, hybrid deep URL embeddings, optional opt-in DNS/reputation enrichment, and CI/CD retraining.
