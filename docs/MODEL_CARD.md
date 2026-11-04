---
license: mit
tags:
- tabular-classification
- tabular-regression
- credit-risk
- onnx
---
# Loan Risk Assessment · selected models and reproducible public data

Author: Abdul Moiz. [Source project](https://github.com/moizishere-droid/loan-risk-system).

| Task | Held-out rows | Current result |
|---|---:|---|
| Default classification | 4,865 | F1 **0.8375**, ROC-AUC **0.9498**, accuracy **93.44%** |
| Interest-rate regression | 4,401 | R² **0.9070**, RMSE **0.9746 percentage points**, MAE **0.7509 percentage points** |
| Borrower segmentation | 4,865 | Silhouette **0.2336** |
| New-applicant chain, using a predicted rate | 4,401 | F1 **0.8428**, ROC-AUC **0.9485** |

The release contains the current LightGBM classifier, Random Forest regressor, spherical GMM, ONNX equivalents, small fitted transformers, feature schema and selected metadata. Public raw/cleaned data, profile-group assignments and task splits support reproduction. Current files replace prior active files at the same paths; four superseded independent production pipelines are removed by the user-operated upload helper.

Approximately 70/15/15 shared profile-group splitting; training-only learned transforms; validation-only candidate selection; fixed classification threshold 0.6; zero matching-profile group overlap. No current CV claim is made. Loan grade is already lender-assigned. The outcome column never enters regression features.

These are results from a controlled rebuild of a previously explored public dataset, not an independent external validation. The dataset has no borrower IDs: exact application-time profile grouping prevents matching profiles crossing partitions but cannot prove that different profiles belong to different real people. Loan grade must already be assigned when the system is used. Scores do not establish fairness, causality, calibration for a bank, or future economic performance.

Dataset: [laotse/credit-risk-dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset). The raw source CSV is unchanged, SHA-256 `ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8`. Code licensing is MIT; public data retains its source license. Models are provided for educational demonstration, not autonomous real lending decisions.

Use the source repository's `models/artifact_manifest.json`, updated after upload, to identify the exact Hub commit and hashes. Never deserialize arbitrary untrusted Joblib files. Runtime code ships the matching notebook-fitted transformers and checks selected artifact hashes. See the source README for application setup and reproduction.
