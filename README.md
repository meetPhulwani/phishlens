# PhishLens

**Explainable and Lightweight Phishing URL Detection Using Machine Learning**

PhishLens is a reproducible experimental comparison of classical ML classifiers
for phishing URL detection on the UCI PhiUSIIL dataset, with a Streamlit
dashboard for exploring results and analyzing URLs offline.

## 1. Problem statement

Phishing URLs remain a dominant initial-access vector. Production detectors
must balance accuracy against inference cost and interpretability. This project
measures that trade-off empirically; it does **not** propose a novel algorithm.

## 2. Research question and hypotheses

> *How much can the feature set be reduced in phishing URL classification while
> preserving detection performance, and what trade-offs emerge between
> predictive performance, inference time, and interpretability?*

- **H1:** A small subset of features (top-10 by Random Forest importance)
  retains nearly all predictive performance of the full 48-feature set.
- **H2:** Feature reduction lowers training and inference cost.
- **Predeclared acceptance threshold (set before the final comparison):** the
  reduced model is acceptable if test F1 drops by **less than 0.01** versus the
  full-feature model of the same algorithm.

## 3. Dataset

UCI **PhiUSIIL Phishing URL Dataset** (id 967) — 235,795 records, 56 columns
(54 features + `FILENAME` + `label`). See [`data/README.md`](data/README.md)
for download instructions, license (CC BY 4.0), target definition, and the
leakage analysis. Key decisions:

- Raw `label`: 1 = legitimate, 0 = phishing (verified against sample URLs).
  PhishLens inverts it so **phishing = 1 is the positive class** everywhere.
- 425 duplicate-URL rows dropped → 235,370 records
  (100,520 phishing / 134,850 legitimate, ≈ 43% / 57%).
- No missing values; no fully duplicated rows.
- **Excluded for leakage:** `URLSimilarityIndex` (exactly 100.0 for every
  legitimate record — a near-deterministic target proxy) and
  `TLDLegitimateProb` (target encoding of TLD computed over the full dataset).
- **Excluded identifiers/text:** `FILENAME`, `URL`, `Domain`, `TLD`, `Title`.
- Remaining **48 eligible numeric features** (URL-lexical + webpage-derived).

## 4. Technology stack

Python 3.11 · pandas · NumPy · scikit-learn · matplotlib/seaborn · SHAP ·
Streamlit · joblib · pytest. Everything runs locally and offline.

## 5. Architecture and data flow

```
PhiUSIIL CSV ──> data_loader (validate, dedup, invert label)
             ──> stratified 80/20 split (seed 42)
             ──> preprocessing pipelines (imputer [+ scaler for LogReg])
             ──> Experiment A: LogReg / DecisionTree / RandomForest, 48 features
             ──> Experiment B: RF importance on TRAIN only -> top-10 -> retrain
             ──> URL-string model: 15 lexical features from raw URLs -> RF
             ──> Experiment C: SHAP TreeExplainer on reduced RF
             ──> models/*.joblib + metadata.json
             ──> reports/results/model_comparison.csv + figures/*.png
                                        │
                              app.py (Streamlit) loads artifacts, never retrains
```

```
PhishLens/
├── app.py                     # Streamlit dashboard (4 pages)
├── config/config.yaml         # paths, seed, split, model & selection options
├── data/                      # dataset (not committed) + data README
├── models/                    # trained pipelines + metadata.json (generated)
├── notebooks/exploration.ipynb
├── reports/results/           # model_comparison.csv, figures/ (generated)
├── src/
│   ├── data_loader.py         # load, validate, dedup, split
│   ├── preprocessing.py       # leakage-safe sklearn pipelines
│   ├── feature_selection.py   # train-only RF importance
│   ├── train.py               # full experiment pipeline (entry point)
│   ├── evaluate.py            # metrics, confusion matrix, inference timing
│   ├── explainability.py      # SHAP + permutation fallback
│   ├── url_features.py        # lexical URL feature extractor + validation
│   ├── predict.py             # artifact loading + offline inference API
│   └── plots.py               # figure generation
└── tests/                     # pytest suite (30 tests)
```

## 6. Feature definitions

- **Tabular models (48 features):** the PhiUSIIL precomputed features — URL
  lexical statistics (length, character ratios, obfuscation), domain properties
  (IP host, subdomains, HTTPS) and webpage-derived features (lines of code,
  images, scripts, external references, social links, copyright, forms...).
  Definitions come from the dataset documentation / PhiUSIIL paper.
- **URL-string model (15 lexical features):** recomputed from the raw URL text
  only — documented in the docstring of [`src/url_features.py`](src/url_features.py)
  (length, dots, hyphens, digits, subdomains, IP host, `@`, path separators,
  query params, HTTPS, special characters, suspicious tokens, hostname entropy).

## 7. Experimental methodology

- Stratified 80/20 train/test split, `random_state = 42`
  (188,296 train / 47,074 test). The test set is untouched by model fitting
  **and** feature selection.
- Default hyperparameters from config (no tuning was performed, so no
  validation-set protocol was needed; documented as a limitation).
- Feature selection: impurity-based RF importance **fitted on the training
  split only**; top-10 features retained.
- Inference timing: mean of 20 repeated `predict` calls over a fixed
  1,000-record test batch, model already in memory (prediction time only,
  excludes model loading). Single machine, so timings are comparable across
  models here but not across hardware.
- Explainability: SHAP TreeExplainer on the reduced Random Forest over a
  2,000-record test sample; permutation importance as automatic fallback.
  SHAP output is model attribution, **not** causal explanation.

## 8. Results (actual executed run, 2026-11-02)

| Model | Feature set | Accuracy | Precision | Recall | F1 | ROC-AUC | Inference (ms/1k rec) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | full (48) | 0.9992 | 0.9996 | 0.9985 | 0.9991 | 1.0000 | 2.86 |
| Decision Tree | full (48) | 0.9990 | 0.9988 | 0.9990 | 0.9989 | 0.9990 | 2.52 |
| Random Forest | full (48) | 0.9998 | 0.9998 | 0.9998 | 0.9998 | 1.0000 | 40.05 |
| Logistic Regression | reduced (10) | 0.9969 | 0.9961 | 0.9967 | 0.9964 | 0.9998 | 1.97 |
| Decision Tree | reduced (10) | 0.9983 | 0.9976 | 0.9985 | 0.9980 | 0.9983 | 1.58 |
| Random Forest | reduced (10) | 0.9990 | 0.9990 | 0.9988 | 0.9989 | 0.9999 | 32.95 |
| Random Forest | lexical (15, URL-only) | 0.9951 | 0.9971 | 0.9914 | 0.9943 | 0.9965 | 35.86 |

Positive class = phishing; test set = 47,074 records; seed = 42.

**Findings.** All three algorithms exceed 0.99 F1 on this dataset even after
leakage removal. Reducing 48 → 10 features costs at most **0.0027 F1**
(all three models pass the predeclared < 0.01 threshold) while cutting RF
training time 11.5 s → 6.9 s and speeding up inference. The URL-only lexical
model is clearly weaker in recall (0.9914 vs 0.9998), quantifying the value of
webpage-derived features. Selected top-10 features: `NoOfExternalRef`,
`LineOfCode`, `NoOfImage`, `NoOfSelfRef`, `NoOfJS`, `HasSocialNet`, `NoOfCSS`,
`HasCopyrightInfo`, `IsHTTPS`, `NoOfOtherSpecialCharsInURL`.

Accuracy alone is not sufficient because classes are imbalanced (43/57);
phishing-class precision/recall/F1 and ROC-AUC are therefore reported.

## 9. Setup (Windows)

```powershell
# 1. Install dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. Get the dataset (see data/README.md)
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip" -OutFile data\phiusiil.zip
Expand-Archive data\phiusiil.zip -DestinationPath data\

# 3. Train all models and generate results (~2 min on a modern laptop)
python -m src.train

# 4. Launch the dashboard
streamlit run app.py

# 5. Run the tests
python -m pytest tests -q
```

**Google Colab:** upload the project folder, `!pip install -r requirements.txt`,
place the CSV in `data/`, then `!python -m src.train`. Streamlit requires a
tunnel (e.g. `ngrok`) on Colab; the training pipeline and results work as-is.

**Low-memory machines:** set `dataset.sample_size` in `config/config.yaml`
(e.g. `20000`) for a stratified subsample; the metadata records the size used.

## 10. Outputs

| Artifact | Location |
|---|---|
| Comparison table | `reports/results/model_comparison.csv` |
| RF feature ranking | `reports/results/rf_feature_importances.csv` |
| SHAP global ranking | `reports/results/shap_global_importance.json` |
| Figures (6 PNGs) | `reports/results/figures/` |
| Trained pipelines (7) | `models/*.joblib` |
| Run metadata (seed, split, features, timings) | `models/metadata.json` |

## 11. Security posture

The app performs **offline inference only**: it never fetches entered URLs,
scrapes pages, or calls third-party scanners. Inputs are validated (scheme,
hostname, length ≤ 2048). Only load joblib artifacts you trained yourself —
unpickling untrusted files can execute code.

## 12. Limitations

- **Dataset-specific results.** PhiUSIIL's legitimate URLs are largely
  well-formed HTTPS homepages; near-perfect scores reflect this dataset's
  separability and will not transfer to live traffic. No cross-dataset
  evaluation was performed.
- **Temporal drift ignored.** The split is random, not time-based; real
  phishing campaigns evolve.
- The **URL-string model** sees only lexical patterns; a benign-looking URL on
  a compromised host will fool it. A *legitimate* verdict is never a safety
  guarantee.
- Webpage-derived features assume the page was fetched at collection time; the
  CSV-row mode therefore classifies dataset-style records, not live sites.
- **No hyperparameter tuning** (defaults throughout); results are strong enough
  that tuning was unnecessary for the research question.
- SHAP values are model attributions, not causal claims.

## 13. Future improvements

Cross-dataset / time-split validation; calibrated probabilities; a character
n-gram URL model; cost-sensitive thresholds; periodic retraining workflow.
