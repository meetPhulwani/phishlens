# PhishLens — Technical Project Report Outline

A concise skeleton for the written report. Every number referenced below comes
from the executed run recorded in `reports/results/model_comparison.csv` and
`models/metadata.json` (seed 42, 2026-11-02). Do not add literature-survey
claims or metrics that are not backed by a cited source or these artifacts.

## 1. Introduction
- Phishing URLs as an initial-access vector; motivation for lightweight,
  interpretable detection.
- Contribution statement: a reproducible experimental comparison (explicitly
  not a novel algorithm).
- Research question + hypotheses H1/H2 and the predeclared acceptance
  threshold (F1 drop < 0.01), stated before results.

## 2. Dataset
- PhiUSIIL (UCI id 967): 235,795 records, 54 features + filename + label;
  CC BY 4.0; cite Prasad & Chandra (2023).
- Verified target semantics (label 1 = legitimate), inversion so phishing is
  the positive class.
- Data audit: no missing values, 425 duplicate URLs removed, class balance
  100,520 / 134,850.
- Leakage analysis (a key methodological point of the report):
  `URLSimilarityIndex` ≡ 100 for legitimate records; `TLDLegitimateProb` is a
  dataset-wide target encoding. Both excluded; identifiers excluded; 48
  eligible features remain.

## 3. Methodology
- Stratified 80/20 split, seed 42; test set isolated from fitting AND feature
  selection.
- Preprocessing pipelines (median imputer; scaling for logistic regression
  only) fitted on training data inside sklearn Pipelines.
- Experiment A: LogReg / Decision Tree / Random Forest, default
  hyperparameters (document that no tuning was done and why).
- Experiment B: train-only RF impurity importance → top-10 features → retrain
  all three models; consistent evaluation protocol.
- URL-string model: 15 recomputed lexical features (definitions table from
  `src/url_features.py`); same split rows.
- Experiment C: SHAP TreeExplainer (2,000-record test sample) + permutation
  fallback; attribution-vs-causation caveat.
- Evaluation protocol: metric set, positive-class definition, inference-timing
  conditions (1,000-record batch × 20 repeats, prediction time only, single
  machine).

## 4. Results
- Reproduce the 7-row comparison table (README §8).
- Full-vs-reduced deltas per model and verdicts against the predeclared
  threshold (all pass; max drop 0.0027 for logistic regression).
- Training/inference time changes; lexical-model recall gap (0.9914 vs 0.9998)
  as the cost of URL-only features.
- Figures: class distribution, confusion matrices, metric comparison,
  full-vs-reduced, RF importance, SHAP summary.

## 5. Discussion
- Interpretation: webpage-derived features (external refs, page size, assets)
  dominate; what the top-10 set says about the dataset's construction.
- Why near-perfect scores should NOT be read as solved-problem evidence
  (dataset separability, collection bias, no temporal split).
- Trade-off answer to the research question.

## 6. Limitations and threats to validity
- Single dataset, random (not temporal) split, no cross-dataset test,
  no hyperparameter tuning, SHAP assumptions, adversarial adaptability.

## 7. Conclusion and future work
- H1/H2 outcomes; proposed extensions (time-split evaluation, n-gram URL
  model, calibration, retraining cadence).

## Appendices
- A: full feature list and exclusion table.
- B: reproduction commands and environment (Python 3.11.2, package versions
  from requirements.txt).
- C: test-suite summary (30 passing tests).
