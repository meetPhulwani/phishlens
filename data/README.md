# Dataset: UCI PhiUSIIL Phishing URL Dataset

- **Source:** https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset
- **Direct download:** https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip
- **Accessed:** 2026-11-02
- **License:** Creative Commons Attribution 4.0 (CC BY 4.0), per the UCI page.
- **Citation:** Prasad, A. & Chandra, S. (2023). *PhiUSIIL: A diverse security
  profile empowered phishing URL detection framework based on similarity index
  and incremental learning.* Computers & Security.

## Setup

Download the zip from the link above and extract
`PhiUSIIL_Phishing_URL_Dataset.csv` into this `data/` folder, or run:

```powershell
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip" -OutFile data\phiusiil.zip
Expand-Archive data\phiusiil.zip -DestinationPath data\
```

Expected file: `data/PhiUSIIL_Phishing_URL_Dataset.csv` (~57 MB, 235,795 rows,
56 columns). The CSV path can be changed in `config/config.yaml`.

## Target definition

Raw column `label`: **1 = legitimate, 0 = phishing** (verified against sample
URLs). PhishLens inverts this to `is_phishing` so that **phishing = 1 is the
positive class** in all reported metrics.

## Columns excluded from training

| Column | Reason |
|---|---|
| `FILENAME`, `URL`, `Domain`, `TLD`, `Title` | identifiers / free text |
| `URLSimilarityIndex` | leakage: exactly 100.0 for every legitimate record |
| `TLDLegitimateProb` | leakage: target encoding computed over the full dataset |

425 duplicate-URL rows are dropped at load time to avoid train/test
contamination, leaving 235,370 records.
