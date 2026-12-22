# External Generalization Benchmark Report

Generated: 2026-11-05T05:04:26.157936+00:00
Dataset size: 70 records (40 legitimate, 30 confirmed phishing)

## 1. Overall Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score | False-Positive Rate (FPR) | False-Negative Rate (FNR) | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Char n-gram + Calibrated LR (Primary)** | **0.4714** | **0.4478** | **1.0000** | **0.6186** | **0.9250** | **0.0000** | **1.0000** |
| Lexical Random Forest (Legacy) | 0.4714 | 0.4478 | 1.0000 | 0.6186 | 0.9250 | 0.0000 | 0.5221 |

## 2. Confusion Matrices (External Dataset)

### Primary Character n-gram LR Model
- True Negatives (Legitimate correctly identified): 3 / 40
- False Positives (Legitimate misclassified as phishing): 37
- False Negatives (Phishing missed as legitimate): 0
- True Positives (Phishing correctly identified): 30 / 30

### Lexical Random Forest Model
- True Negatives: 3
- False Positives: 37
- False Negatives: 0
- True Positives: 30

## 3. Performance Sliced by Category (Primary Model)

| Category | Count | Accuracy | Mean Phishing Probability | Outcome Tiers |
|---|---|---|---|---|
| `legitimate_subdomain` | 3 | 0.0% | 1.000 | likely_phishing: 3 |
| `legitimate_with_fragment` | 2 | 0.0% | 0.997 | likely_phishing: 2 |
| `legitimate_with_path` | 19 | 0.0% | 0.987 | likely_phishing: 19 |
| `legitimate_with_query` | 2 | 0.0% | 0.951 | likely_phishing: 2 |
| `phishing_brand_impersonation` | 7 | 100.0% | 1.000 | likely_phishing: 7 |
| `phishing_credential_harvester` | 1 | 100.0% | 1.000 | likely_phishing: 1 |
| `phishing_crypto_scam` | 3 | 100.0% | 1.000 | likely_phishing: 3 |
| `phishing_encoded_redirect` | 1 | 100.0% | 1.000 | likely_phishing: 1 |
| `phishing_homoglyph` | 1 | 100.0% | 1.000 | likely_phishing: 1 |
| `phishing_ip_host` | 1 | 100.0% | 1.000 | likely_phishing: 1 |
| `phishing_ip_port_fragment` | 1 | 100.0% | 1.000 | likely_phishing: 1 |
| `phishing_punycode` | 3 | 100.0% | 1.000 | likely_phishing: 3 |
| `phishing_subdomain_spoof` | 7 | 100.0% | 1.000 | likely_phishing: 7 |
| `phishing_suspicious_tld` | 5 | 100.0% | 1.000 | likely_phishing: 5 |
| `top_legitimate_root` | 14 | 21.4% | 0.763 | likely_phishing: 11, likely_legitimate: 3 |
