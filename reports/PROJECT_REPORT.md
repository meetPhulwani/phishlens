# PhishLens

## Explainable and Lightweight Phishing URL Detection Using Machine Learning

**Project Report**

| | |
|---|---|
| Project type | Machine Learning (Semester 5) |
| Language / tools | Python 3.11, scikit-learn, Streamlit, SHAP |
| Dataset | UCI PhiUSIIL Phishing URL Dataset (235,795 records) |
| Report date | November 2026 |

---

## Abstract

Phishing is one of the most common ways attackers trick people into giving away
passwords and personal information. This project, **PhishLens**, builds and
compares machine-learning models that classify URLs as *phishing* or
*legitimate* using the public PhiUSIIL dataset from the UCI Machine Learning
Repository.

The main question we studied was: **how many features can we remove while still
detecting phishing accurately, and what do we gain or lose by removing them?**

We trained three classifiers (Logistic Regression, Decision Tree, and Random
Forest) on 48 features, then again on only the 10 most important features. The
result: using just 10 features instead of 48 reduced the F1-score by at most
**0.0027** while making training and prediction faster. We also trained a
smaller model that works on the URL text alone, and we used SHAP to explain
which features the models rely on. Everything runs locally through a Streamlit
web dashboard, and the whole experiment can be reproduced with one command.

This project does **not** invent a new algorithm. Its contribution is a
careful, honest, reproducible comparison — including the discovery and removal
of two "leaky" dataset columns that would otherwise make the results look
unrealistically perfect.

---

## 1. Introduction

A phishing website pretends to be a trusted site (a bank, an email provider, a
payment service) to steal login details. Browsers and security companies use
blocklists, but new phishing sites appear faster than lists can be updated.
Machine learning offers a complementary approach: learn the *patterns* that
phishing URLs and pages tend to share, and flag new ones automatically.

A practical detector has to balance three things:

1. **Accuracy** — catching phishing without flagging safe sites.
2. **Speed** — predictions must be fast enough to run on every URL a user visits.
3. **Explainability** — a security analyst should be able to see *why* a URL
   was flagged.

Fewer features generally means faster and easier-to-explain models, but
possibly lower accuracy. PhishLens measures this trade-off on real data.

---

## 2. Problem Statement

Given a record describing a URL (and, in this dataset, properties of the
webpage behind it), classify it as **phishing** or **legitimate**, and answer:

> How much can the feature set be reduced in phishing URL classification while
> preserving detection performance, and what trade-offs emerge between
> predictive performance, inference time, and interpretability?

---

## 3. Objectives

1. Load and carefully audit the PhiUSIIL dataset (labels, duplicates, leakage).
2. Train and compare three standard classifiers on a fair, leakage-free setup.
3. Select a small subset of important features and measure what accuracy is
   lost by using only that subset (with a success threshold decided *before*
   looking at the results).
4. Explain model predictions globally and for individual URLs using SHAP.
5. Provide a usable local web dashboard for exploring results and analyzing URLs.
6. Document everything so the experiment can be reproduced exactly.

**Hypotheses (stated before running the final comparison):**

- **H1:** A top-10 feature subset keeps nearly all of the predictive
  performance of the full 48-feature set. We predeclared the reduced model as
  "acceptable" if its F1-score drops by **less than 0.01**.
- **H2:** Feature reduction lowers training and prediction time.

---

## 4. Dataset

**Source:** UCI Machine Learning Repository, dataset id 967 —
*PhiUSIIL Phishing URL Dataset* (Prasad & Chandra, 2023). License: CC BY 4.0.
Downloaded on 2026-11-02.

**Size:** 235,795 records and 56 columns (54 features plus a filename column
and the label).

**Label meaning (verified, not assumed):** in the raw data, `label = 1` means
*legitimate* and `label = 0` means *phishing*. We checked this by reading
actual URLs from each class — the `label = 1` rows are real university and
organization homepages. Because the interesting class is phishing, we inverted
the label so that **phishing = 1 is the "positive" class** in every metric in
this report. So "precision" always means "of the URLs we called phishing, how
many really were phishing", and "recall" means "of all real phishing URLs, how
many did we catch".

**Data quality:** the dataset has no missing values and no fully duplicated
rows. However, 425 rows share the same URL with another row. We removed these
duplicates (keeping the first copy) so that the same URL can never appear in
both the training set and the test set. This left **235,370 records**:
100,520 phishing (42.7%) and 134,850 legitimate (57.3%).

### 4.1 The leakage problem (important)

While auditing the data we found two columns that "leak" the answer:

- **`URLSimilarityIndex`** equals exactly **100.0 for every single legitimate
  record** (its standard deviation within that class is zero). A model given
  this column barely needs to learn anything — the column practically *is* the
  label. Any paper or project reporting ~100% accuracy on this dataset with
  this column included is measuring leakage, not skill.
- **`TLDLegitimateProb`** is the probability that a URL's top-level domain
  (.com, .org, .tk, ...) is legitimate — computed **over the entire dataset**,
  including rows that end up in the test set. This quietly feeds test-set
  label statistics into training.

Both columns were **excluded from all models**, along with five identifier/text
columns (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`) that are not meaningful
model inputs. That left **48 eligible numeric features**: URL-text statistics
(length, digits, special characters, subdomains, HTTPS, obfuscation) and
webpage-content features (lines of HTML code, number of images/scripts/
stylesheets, external links, social-media links, copyright text, forms, etc.).

---

## 5. Technology Stack

| Purpose | Tool |
|---|---|
| Data handling | pandas, NumPy |
| Models, metrics, pipelines | scikit-learn |
| Plots | matplotlib, seaborn |
| Explanations | SHAP (TreeExplainer) |
| Web dashboard | Streamlit |
| Saving models | joblib |
| Automated tests | pytest |

Everything runs offline on a normal laptop. There are no databases, cloud
services, or external APIs.

---

## 6. Methodology

### 6.1 Train/test split

The data was split **80% / 20%** (188,296 training rows, 47,074 test rows)
with stratification, so both parts keep the same phishing/legitimate ratio.
The random seed is fixed at **42**, so the split is identical on every run.
The test set was never used for fitting models **or for choosing features** —
it was only touched at the very end, to measure final performance.

### 6.2 Preprocessing

All preprocessing lives inside scikit-learn Pipelines, which means it is
fitted on training data only and applied automatically at prediction time:

- a median imputer (the dataset has no missing values, but this makes the
  saved model robust to incomplete inputs later);
- standard scaling **only** for Logistic Regression — tree models do not need
  scaling, so they receive the raw feature values.

No hyperparameter tuning was performed; all models use documented default
settings from the config file. (Results were strong enough that tuning was not
needed to answer the research question — noted as a limitation.)

### 6.3 Experiment A — three baseline models, full features

Logistic Regression, Decision Tree (max depth 20), and Random Forest
(100 trees) were each trained on the 48 eligible features and evaluated on the
held-out test set.

### 6.4 Experiment B — feature reduction

A Random Forest was fitted **on the training data only**, and its built-in
feature-importance scores ranked all 48 features. The **top 10** were kept:

`NoOfExternalRef`, `LineOfCode`, `NoOfImage`, `NoOfSelfRef`, `NoOfJS`,
`HasSocialNet`, `NoOfCSS`, `HasCopyrightInfo`, `IsHTTPS`,
`NoOfOtherSpecialCharsInURL`

All three models were retrained using only these 10 features and evaluated on
the **same** test set, using the same metrics and the same timing procedure.

### 6.5 The URL-string model

The 48 features include webpage-content measurements that you simply cannot
compute from a URL typed into a textbox — you would need to download the page.
So a trained tabular model cannot honestly accept a raw URL.

To support raw-URL analysis anyway, we built a **separate lexical model**: 15
features computed purely from the URL text (length, hostname length, dots,
hyphens, digits, subdomain count, IP-address host, `@` symbol, path depth,
query parameters, HTTPS, special characters, suspicious words like "login" /
"verify" / "secure", and hostname randomness measured by entropy). These
features were recomputed from every URL in the dataset, using the same
train/test rows, and a Random Forest was trained on them. The dashboard is
explicit about which model is answering and what it can and cannot see.

### 6.6 Evaluation protocol

For every model we report accuracy, precision, recall, F1-score, ROC-AUC, and
the confusion matrix — all on the same 47,074-record test set, with phishing
as the positive class. Because the classes are imbalanced (43/57), accuracy
alone could look good even for a bad model, which is why the phishing-specific
metrics matter.

**Prediction speed** was measured as the average of 20 repeated predictions on
a fixed batch of 1,000 test records, with the model already loaded in memory
(so model-loading time is not mixed into the number). All timings come from
the same machine, so they are comparable with each other but not with other
hardware.

### 6.7 Experiment C — explainability

We used **SHAP TreeExplainer** on the reduced Random Forest over a sample of
2,000 test records to produce a global summary of which features push
predictions toward "phishing" or "legitimate". The dashboard also shows a
per-URL SHAP breakdown for the lexical model. If SHAP were unavailable, the
code automatically falls back to permutation importance.

An important caveat we state everywhere: SHAP explains **what the model
learned from this dataset**, not what *causes* phishing in the real world. For
example, the model learned "HTTPS suggests legitimate" because of how this
dataset was collected — yet plenty of real phishing sites use HTTPS.

---

## 7. Results

### 7.1 Main comparison table (actual executed run, seed 42)

| Model | Features | Accuracy | Precision | Recall | F1 | ROC-AUC | Prediction time (ms per 1,000 URLs) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | full (48) | 0.9992 | 0.9996 | 0.9985 | 0.9991 | 1.0000 | 2.86 |
| Decision Tree | full (48) | 0.9990 | 0.9988 | 0.9990 | 0.9989 | 0.9990 | 2.52 |
| Random Forest | full (48) | 0.9998 | 0.9998 | 0.9998 | 0.9998 | 1.0000 | 40.05 |
| Logistic Regression | reduced (10) | 0.9969 | 0.9961 | 0.9967 | 0.9964 | 0.9998 | 1.97 |
| Decision Tree | reduced (10) | 0.9983 | 0.9976 | 0.9985 | 0.9980 | 0.9983 | 1.58 |
| Random Forest | reduced (10) | 0.9990 | 0.9990 | 0.9988 | 0.9989 | 0.9999 | 32.95 |
| Random Forest | lexical (15, URL text only) | 0.9951 | 0.9971 | 0.9914 | 0.9943 | 0.9965 | 35.86 |

### 7.2 Did feature reduction pass our predeclared threshold?

| Model | F1 (48 features) | F1 (10 features) | Drop | Under 0.01? |
|---|---|---|---|---|
| Logistic Regression | 0.9991 | 0.9964 | 0.0027 | ✔ yes |
| Decision Tree | 0.9989 | 0.9980 | 0.0009 | ✔ yes |
| Random Forest | 0.9998 | 0.9989 | 0.0009 | ✔ yes |

**H1 is supported.** Ten features keep nearly all of the performance.

**H2 is also supported.** Random Forest training time fell from 11.5 s to
6.9 s, and prediction became faster for every model (e.g. Decision Tree:
2.52 → 1.58 ms per 1,000 URLs).

### 7.3 What the URL-only model tells us

The lexical model (URL text only, no webpage information) still reaches an F1
of 0.9943 — but its **recall drops to 0.9914**, meaning it misses roughly
9 phishing URLs per 1,000 where the full model misses almost none. This gap is
the measured value of webpage-content features: knowing what the page looks
like genuinely helps, and a URL-only screener should be treated as a lighter,
weaker first line of defense.

### 7.4 What the models rely on (explainability)

Both the Random Forest importance ranking and the SHAP summary agree on the
story: **webpage richness is the strongest signal.** Legitimate pages tend to
have many external references, more HTML code, more images/scripts/
stylesheets, links to social networks, and copyright text. Phishing pages tend
to be small, thin, hastily built copies. `IsHTTPS` and the number of special
characters in the URL also contribute.

None of this is causal. An attacker who copies a full website or buys a TLS
certificate weakens these signals — a fundamental limitation of any
pattern-based detector.

### 7.5 Generated outputs

All of the following are produced by one command (`python -m src.train`):

- `reports/results/model_comparison.csv` — the table above
- `reports/results/figures/` — six plots: class distribution, confusion
  matrices (all 7 models), metric comparison, full-vs-reduced comparison,
  feature-importance ranking, SHAP summary
- `models/` — seven saved model pipelines plus `metadata.json` recording the
  seed, split sizes, selected features, timing conditions, and acceptance checks

---

## 8. The PhishLens Dashboard

The Streamlit app (`streamlit run app.py`) loads the saved models — it never
retrains on refresh — and has four pages:

1. **Overview** — dataset facts, which columns were excluded and why, and a
   plain-language disclaimer about the limits of ML-based detection.
2. **Model Performance** — the comparison table, charts, confusion matrices,
   and the full-vs-reduced acceptance checks, with the test conditions stated.
3. **URL Analysis** — two honest modes:
   - *Raw URL*: the lexical model analyzes a typed URL. The app shows the
     predicted class, the probability, a warning when the probability is close
     to 50%, the exact 15 features it extracted, and a SHAP breakdown. **No
     network request is ever made to the URL.**
   - *CSV feature row*: classifies records that follow the dataset's 48-column
     schema with the full model. Missing columns produce a clear error —
     values are never silently made up.
4. **Explainability** — the global importance ranking, the SHAP summary plot,
   and a plain-English table explaining what each top feature means.

Input validation covers empty input, overly long URLs (limit 2,048
characters), unsupported schemes (only http/https), and malformed hostnames.

---

## 9. Testing

A pytest suite of **30 tests** covers: dataset schema checks, label-mapping
correctness, exclusion of the leaky columns, stratified and seeded splitting,
missing-value handling, model training and prediction, metric generation, URL
feature extraction, rejection of invalid inputs, saved-artifact loading, and
consistency of feature order between training and prediction.

**Result: 30 passed, 0 failed, 0 skipped** (about 10 seconds).

---

## 10. Limitations (honest ones)

1. **The near-perfect scores belong to this dataset, not to the real world.**
   PhiUSIIL's legitimate URLs are mostly clean, well-formed HTTPS homepages,
   which makes the two classes unusually easy to separate. On live traffic the
   gap between classes is far messier.
2. **No time-based evaluation.** We split randomly, but real phishing evolves —
   a model trained on last year's campaigns may miss next year's. A
   time-ordered split would be the correct next experiment.
3. **The webpage features are frozen.** They describe pages as they were when
   the dataset was collected. The CSV-row mode therefore classifies
   dataset-style records, not live websites.
4. **A "legitimate" verdict is not a safety guarantee.** The model knows
   training-data patterns, not current threat intelligence.
5. **No hyperparameter tuning** was performed (defaults only).
6. **Attackers adapt.** Every signal the model uses can be imitated.

---

## 11. Conclusion

PhishLens answers its research question concretely: on the PhiUSIIL dataset,
**48 features can be cut to 10 with an F1 loss of at most 0.0027**, while
training roughly twice as fast and predicting faster — and the 10 remaining
features are easy to explain to a human. A URL-text-only model is viable as a
lightweight screener but measurably misses more phishing (recall 0.9914 vs
0.9998), quantifying the value of webpage content. Equally important, the
project shows why data auditing matters: without removing the two leaky
columns, every number in this report would have been meaninglessly perfect.

**Future work:** evaluation across a second dataset and across time,
probability calibration, a character-level URL model, and a retraining
schedule to handle drift.

---

## 12. How to Reproduce

```powershell
pip install -r requirements.txt       # 1. install dependencies
# 2. download the dataset (see data/README.md) into data/
python -m src.train                   # 3. run all experiments (~2 min)
streamlit run app.py                  # 4. open the dashboard
python -m pytest tests -q             # 5. run the 30 tests
```

---

## 13. References

1. Prasad, A., & Chandra, S. (2023). *PhiUSIIL: A diverse security profile
   empowered phishing URL detection framework based on similarity index and
   incremental learning.* Computers & Security.
2. UCI Machine Learning Repository, Dataset 967: PhiUSIIL Phishing URL
   Dataset. https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset
3. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting
   Model Predictions* (SHAP). Advances in Neural Information Processing Systems.
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.*
   Journal of Machine Learning Research, 12, 2825–2830.
