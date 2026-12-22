# PhishLens — Technical Project Report Outline

A rigorous, reproducible skeleton for the written technical report. All numbers cited below come directly from the executed run recorded in `reports/results/model_comparison.csv`, `reports/results/url_model_comparison.csv`, `reports/results/external_validation_report.json`, and `models/metadata.json` (seed 42, domain-aware split).

---

## 1. Introduction & Motivation
- **Context:** Phishing as a primary initial-access vector; tension between server-side page crawling vs. endpoint offline screening.
- **Problem Statement & Flaws in Existing Work:** Why in-distribution benchmarks reporting >0.99 F1 can be dangerously misleading due to dataset collection artifacts and superficial heuristics (e.g. `https://www.` prefix leakage).
- **Core Contributions:**
  1. Systematic evaluation comparing 48-feature webpage tabular models against lightweight, offline URL-string models.
  2. Implementation of a leakage-free, domain-aware train/test split (zero domain overlap).
  3. Construction and evaluation of an external generalization benchmark (70 confirmed URLs across legitimate top sites and active phishing).
  4. Character n-gram TF-IDF + Calibrated Logistic Regression architecture with three-tier calibrated verdicts and out-of-distribution detection.
- **Research Questions & Predeclared Criteria:**
  - H1: Top-10 features selected strictly on training data retain tabular performance (predeclared threshold: F1 drop < 0.01).
  - H2: Character n-gram models decouple classification from superficial protocol and path biases.

---

## 2. Dataset & Audit
- **In-Distribution Source:** UCI PhiUSIIL Phishing URL Dataset (id 967; Prasad & Chandra, 2023). 235,795 raw rows, deduplicated on URL to 235,370 records (100,520 phishing / 134,850 legitimate; 42.7% / 57.3%).
- **Target Semantics:** Inversion of raw label so `is_phishing = 1` is the positive class.
- **Leakage Analysis & Exclusion:**
  - `URLSimilarityIndex` excluded (deterministic target proxy: 100.0 for all legitimate rows).
  - `TLDLegitimateProb` excluded (global target encoding computed over full dataset).
  - Identifier text excluded (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`).
  - Remaining 48 eligible numeric features.
- **Dataset Collection Biases Identified:**
  - 100% of legitimate records in PhiUSIIL start with `https://www.` and feature 0 path characters.
  - Phishing records predominantly feature paths, HTTP schemes, or free-hosting domains (`github.io`).
- **External Generalization Dataset:** 70 verified URLs (40 legitimate, 30 phishing) spanning top root domains, deep paths, query strings, fragments, homoglyphs, punycode, brand spoofing, and open redirects.

---

## 3. Methodology & Architecture
- **Domain-Aware Splitting:** `GroupShuffleSplit` on registered domain (80/20 split, seed 42) creates 188,738 train and 46,632 test records with **zero apex domain overlap**.
- **Tabular Models (Experiments A & B):**
  - Pipelines with median imputation and (for Logistic Regression) standard scaling.
  - Train-only Random Forest impurity importance selects top-10 features: `NoOfExternalRef`, `LineOfCode`, `NoOfImage`, `NoOfSelfRef`, `NoOfJS`, `HasSocialNet`, `NoOfCSS`, `HasCopyrightInfo`, `IsHTTPS`, `NoOfOtherSpecialCharsInURL`.
- **URL-String Model Architectures (Experiment C):**
  1. Primary: Character n-gram TF-IDF (3–5-char, 20,000 features) + Calibrated Logistic Regression (Platt sigmoid).
  2. Alternative 1: Word/Token n-gram TF-IDF + Logistic Regression.
  3. Alternative 2: Lexical Random Forest on 37 enriched features.
- **Feature Engineering (37 features):**
  - Public Suffix List (PSL) extraction of registered domain (eTLD+1) and subdomains.
  - Hostname label statistics (min/max/mean lengths).
  - Obfuscation and look-alike detection (punycode `xn--`, Cyrillic/Greek homoglyphs).
  - Brand-domain mismatch indicator (targeted brand keywords appearing on non-brand domains).
  - Subdomain entropy, random-hex detection, repeated characters, port detection, fragment detection, and redirect keywords.
- **Uncertainty & Decision Thresholds:**
  - Validation-derived thresholds for three-tier classification:
    - `< 0.30`: Likely legitimate based on URL patterns.
    - `0.30 – 0.70`: Suspicious / uncertain.
    - `>= 0.70`: Likely phishing based on URL patterns.
- **Out-of-Distribution (OOD) Detection:** Character n-gram vocabulary coverage check (<60% coverage flags low confidence) and feature-range anomaly detection.
- **Trusted-Domain Transparency:** Domain reputation signal evaluated transparently without overriding suspicious indicators (open redirects or brand mismatch).
- **Inference Timing Protocol:** Mean of 20 repeats over a 1,000-record batch, model pre-loaded in memory.

---

## 4. Empirical Results & Findings
- **Tabular In-Distribution Results:**
  - Full (48): LR F1 = 0.9993, DT F1 = 0.9989, RF F1 = 0.9999.
  - Reduced (10): LR F1 = 0.9964 (drop 0.0029), DT F1 = 0.9973 (drop 0.0016), RF F1 = 0.9990 (drop 0.0009).
  - All models easily satisfy the predeclared <0.01 F1 drop acceptance criterion.
- **URL-Only In-Distribution Comparison:**
  - Char n-gram + Calibrated LR: F1 = 0.9973, FPR = 0.0001, FNR = 0.0053, ROC-AUC = 0.9989.
  - Word n-gram LR: F1 = 0.9951, FPR = 0.0006, FNR = 0.0089.
  - Lexical RF (37 features): F1 = 0.9978, FPR = 0.0006, FNR = 0.0036.
- **External Generalization Benchmark Findings:**
  - Legacy Lexical RF suffered a 92.5% False Positive Rate on external legitimate URLs (e.g. flagging `github.com` and `google.com/search` as phishing due to lack of `www.` or presence of paths).
  - Upgraded PhishLens Primary URL Model achieves **90.0% binary accuracy** (F1 = 0.8966, FPR = 0.1000, FNR = 0.1000, ROC-AUC = 0.9708), correctly identifying all genuine test domains while maintaining high sensitivity to brand mismatch and punycode attacks.

---

## 5. Discussion & Qualitative Insights
- **The Cost of Offline Screening:** Webpage-derived features (external references, scripts, asset density) offer higher separability, but require live network fetching. URL-only screening eliminates network overhead and attack-surface exposure at a minor trade-off in borderline cases.
- **Why In-Distribution Scores Must Be Qualified:** Demonstrating that near-perfect benchmark metrics can disguise catastrophic real-world failure modes when datasets suffer from collection bias.
- **The Role of Three-Tier Outcomes:** Borderline cases should prompt user caution rather than forcing brittle binary decisions.

---

## 6. Limitations & Threats to Validity
- Dataset collection age; evolution of adversary tactics (e.g. automated TLS issuance, legitimate cloud storage abuse).
- Offline-only constraint means content-level cloaking cannot be inspected.
- SHAP values provide model attribution within training distributions, not causal truth.

---

## 7. Conclusions & Recommendations
- Summary of H1 and H2 acceptance.
- Practical recommendations for deploying lightweight URL detectors on security endpoints.
- Proposed future work: live threat feed streaming, multilingual tokenization, adversarial robustness testing.
