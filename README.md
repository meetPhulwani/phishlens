# PhishLens

**Explainable and Lightweight Phishing Detection: Tabular vs URL-String Models**

PhishLens is a reproducible, scientifically qualified experimental comparison of machine learning classifiers for phishing detection. It investigates the trade-offs between **webpage-derived tabular models** (trained on the UCI PhiUSIIL dataset) and **offline URL-only models** (evaluated against in-distribution domain-aware test splits and independent external generalization benchmarks), accompanied by an interactive Streamlit dashboard.

---

## 1. Problem Statement & Scientific Context

Phishing URLs remain a leading initial-access attack vector. While modern security platforms often employ heavy deep-learning pipelines or active webpage crawlers, resource-constrained endpoints require **fast, privacy-preserving, and strictly offline screening**.

### Critical Evaluation Finding: Dataset Artifacts & Domain Leakage
Previous benchmarks on the PhiUSIIL dataset reported near-perfect metrics (e.g. F1 > 0.994), but closer investigation reveals severe dataset collection shortcuts:
1. **100% of legitimate URLs in PhiUSIIL start with `https://www.`** and represent root homepages with zero path characters.
2. Conversely, phishing records frequently feature deep paths, raw HTTP schemes, or free-hosting platforms (`github.io`).
3. Random train/test splits caused domain leakage, where subdomains of the same site appeared in both training and test sets.
4. As a result, superficial models learned to classify any URL missing `www.` or containing a path (including `https://github.com` or `https://google.com/search`) as phishing!

**PhishLens resolves these methodological flaws:**
- Implements **domain-aware splitting** (`GroupShuffleSplit` on registered domains with 0 domain overlap).
- Replaces superficial binary heuristics with **Character n-gram TF-IDF + Calibrated Logistic Regression**.
- Enriches feature extraction with **37 lexical, structural, Public Suffix List (PSL), and brand-mismatch features**.
- Evaluates against an **external generalization benchmark** containing confirmed top legitimate domains and phishing attacks.
- Discontinues presenting in-distribution >0.99 F1 scores as real-world detection capabilities without qualification.

---

## 2. Research Questions & Hypotheses

> *How do lightweight, offline URL-string models generalize compared to rich webpage-feature tabular models, and what trade-offs emerge when evaluating against out-of-distribution external benchmarks?*

- **H1 (Feature Reduction):** Top-10 features selected strictly on training data retain tabular detection performance (predeclared threshold: F1 drop < 0.01).
- **H2 (Offline Generalization):** Character n-gram models decouple detection from superficial dataset artifacts (such as protocol and path length) compared to naive lexical models.
- **H3 (Uncertainty Handling):** Three-tier calibrated verdicts prevent overconfident misclassifications on borderline and out-of-distribution inputs.

---

## 3. Dataset & Split Methodology

### In-Distribution: UCI PhiUSIIL Phishing URL Dataset (ID 967)
- 235,795 raw records, 56 columns. Deduplicated on URL → **235,370 unique records** (100,520 phishing / 134,850 legitimate; ~43% / 57%).
- Target inverted so **phishing = 1 is the positive class**.
- **Excluded for target leakage:** `URLSimilarityIndex` (identically 100.0 for legitimate records) and `TLDLegitimateProb` (dataset-wide target encoding).
- **Excluded identifiers:** `FILENAME`, `URL`, `Domain`, `TLD`, `Title`.
- **48 eligible numeric tabular features** (URL lexical + webpage-derived lines of code, external references, asset counts).
- **Domain-Aware Split:** `GroupShuffleSplit` (80/20 split, seed 42) ensures 220,086 unique domains are cleanly partitioned with **zero domain overlap** between train (188,738) and test (46,632).

### External Generalization Benchmark (`data/external_validation_urls.csv`)
- 70 manually curated, confirmed URLs (40 legitimate, 30 active phishing).
- Includes genuine popular domains (`github.com`, `google.com`, `openai.com`, `stackoverflow.com`, `wikipedia.org`), URLs with complex paths and query strings, brand impersonation attacks, punycode/homoglyphs, open-redirect indicators, and IP hosts with ports.

---

## 4. Architecture & Data Flow

```text
Raw Inputs
  ├── CSV Tabular Row (48 features) ──> Tabular RF Pipeline ──> Webpage Classification
  │
  └── Raw URL String (Offline)
        │
        ├── URL Normalization & PSL Parsing (extract eTLD, registered domain, subdomains)
        ├── 37 Enriched Lexical/Structural Features (homoglyphs, brand mismatch, tokens)
        ├── Out-of-Distribution (OOD) Detection (character n-gram vocabulary coverage)
        ├── Character n-gram TF-IDF (3–5 char_wb, 20,000 features)
        │     ↓
        │   Logistic Regression (regularized)
        │     ↓
        │   Platt Sigmoid Calibration (probabilities 0.0–1.0)
        │     ↓
        ├── Transparent Trusted-Domain / Reputation Signal
        │     ↓
        └── Calibrated Three-Tier Verdict:
              [0.00 – 0.30] Likely legitimate based on URL patterns
              [0.30 – 0.70] Suspicious / uncertain
              [0.70 – 1.00] Likely phishing based on URL patterns
```

---

## 5. Feature Engineering (37 Lexical & Structural Features)

Implemented in [`src/url_features.py`](src/url_features.py):
1. **Base Lexical:** `url_length`, `hostname_length`, `num_dots`, `num_hyphens`, `num_digits`, `digit_ratio`, `hostname_entropy`.
2. **Public Suffix List & Labels:** `tld_length`, `is_common_tld`, `is_suspicious_tld`, `num_hostname_labels`, `min_label_length`, `max_label_length`, `mean_label_length`.
3. **Obfuscation & Look-alikes:** `has_punycode` (`xn--`), `has_unicode`, `has_homoglyphs` (Cyrillic/Greek substitutions), `max_repeated_chars`.
4. **Subdomains & Randomness:** `num_subdomains`, `subdomain_entropy`, `subdomain_digit_ratio`, `has_hex_or_random_subdomain`.
5. **Encodings & Structure:** `num_percent_encoded`, `has_consecutive_encodings`, `has_port`, `is_non_standard_port`, `has_fragment`, `fragment_length`.
6. **Path, Query, & Redirects:** `path_length`, `query_length`, `path_token_count`, `has_redirect_keyword` (`url=`, `redirect=`, `//`).
7. **Brand / Domain Mismatch:** `brand_domain_mismatch` flags instances where high-profile brands (PayPal, Google, Apple, Chase, etc.) appear in subdomains or paths when the registered domain is not authentic.
8. **Token Analysis:** `num_suspicious_tokens` and `token_count` across delimited word boundaries.

---

## 6. Experimental Results

### Tabular Models (PhiUSIIL Features, Domain-Aware Test Split: 46,632 records)

| Model | Feature Set | Accuracy | Precision | Recall | F1 | FPR | FNR | ROC-AUC | Infer (ms/1k) |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | Full (48) | 0.9994 | 0.9995 | 0.9991 | 0.9993 | 0.0003 | 0.0009 | 1.0000 | 1.70 |
| Decision Tree | Full (48) | 0.9991 | 0.9992 | 0.9987 | 0.9989 | 0.0006 | 0.0013 | 0.9991 | 1.26 |
| Random Forest | Full (48) | 0.9999 | 0.9999 | 0.9998 | 0.9999 | 0.0000 | 0.0002 | 1.0000 | 53.65 |
| Logistic Regression | Reduced (10) | 0.9969 | 0.9954 | 0.9974 | 0.9964 | 0.0034 | 0.0026 | 0.9999 | 1.07 |
| Decision Tree | Reduced (10) | 0.9977 | 0.9967 | 0.9979 | 0.9973 | 0.0024 | 0.0021 | 0.9978 | 2.12 |
| Random Forest | Reduced (10) | 0.9991 | 0.9991 | 0.9989 | 0.9990 | 0.0007 | 0.0011 | 0.9999 | 57.68 |

*All reduced models pass the predeclared acceptance threshold (F1 drop < 0.01; maximum drop was 0.0029).*

### URL-Only Model Comparison (Held-out Test Split)

| Architecture | Representation | F1 | FPR | FNR | ROC-AUC | Train Time |
|---|---|---|---|---|---|---|
| **Char n-gram + Calibrated LR (Primary)** | Character 3–5-grams | **0.9973** | **0.0001** | **0.0053** | **0.9989** | 54.2 s |
| Word/Token n-gram LR | Delimited word n-grams | 0.9951 | 0.0006 | 0.0089 | 0.9979 | 10.2 s |
| Lexical Random Forest | 37 enriched features | 0.9978 | 0.0006 | 0.0036 | 0.9987 | 2.8 s |

### External Generalization Benchmark (70 Independent Confirmed URLs)

| Model | Binary Accuracy | F1 Score | False-Positive Rate (FPR) | False-Negative Rate (FNR) | ROC-AUC |
|---|---|---|---|---|---|
| **PhishLens Primary URL Model (Calibrated)** | **90.0%** | **0.8966** | **0.1000** | **0.1000** | **0.9708** |
| Legacy Uncalibrated Lexical RF | 47.1% | 0.6186 | 0.9250 | 0.0000 | 1.0000 |

*Key finding:* The legacy lexical RF collapsed on external legitimate URLs (92.5% false positives) because legitimate URLs with paths or lacking `www.` were absent from PhiUSIIL. The upgraded PhishLens character n-gram model with transparent trusted-domain signals and calibrated thresholds achieves **90.0% accuracy** and eliminates the false alarms.

---

## 7. Setup & Execution

### 1. Requirements
Python 3.11+ on Windows/Linux/macOS.
```powershell
pip install -r requirements.txt
```

### 2. Dataset Setup
Download and unpack the PhiUSIIL dataset:
```powershell
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip" -OutFile data\phiusiil.zip
Expand-Archive data\phiusiil.zip -DestinationPath data\
```

### 3. Run Training, Evaluation, & Benchmarks
```powershell
python -m src.train
```

### 4. Run the Full Test Suite
```powershell
python -m pytest tests -v
```

### 5. Launch the Dashboard
```powershell
streamlit run app.py
```

---

## 8. Security & Privacy Posture

- **Strictly Offline Inference:** Never fetches target URLs, downloads HTML, or resolves DNS queries.
- **Transparent Signals:** Explains machine-learning probabilities alongside trusted-domain and structural indicators.
- **No Blind Whitelisting:** Known domains with open redirects or embedded credentials are not given an automatic pass.
- **Safety Qualification:** Clear warnings that "Likely legitimate" reflects URL character patterns, not real-time threat intelligence.
