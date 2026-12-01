# Phase 11 · Held-out model evaluation

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective and verification procedure

Notebook 09 and [evaluation source](../src/evaluate.py) score the selected ONNX artifacts. Evaluation reconstructs profile groups, checks split rows and target alignment, independently refits preprocessing and feature-scaling statistics on training, checks ordered engineered features, and compares native and ONNX outputs on validation and test for both supervised models.

## 2. Classification results

| Cohort | Rows | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classification validation | 4,861 | 93.52% | 0.9260 | 0.7648 | 0.8377 | 0.9412 | 0.8975 | 0.0583 |
| Classification test | 4,865 | 93.44% | 0.9154 | 0.7718 | 0.8375 | 0.9498 | 0.9084 | 0.0553 |
| Predicted-rate chain test | 4,401 | 93.66% | 0.9315 | 0.7695 | 0.8428 | 0.9485 | 0.9083 | 0.0550 |

The fixed 0.60 threshold yields the following counts. The standalone evaluation uses the recorded rate with fitted imputation for missing values. The chain substitutes an ONNX-predicted rate on the known-rate subset held out from both models. Its different cohort prevents a direct gain claim versus the full standalone test.

| Cohort | True negative | False positive | False negative | True positive |
| --- | ---: | ---: | ---: | ---: |
| Classification validation | 3,733 | 65 | 250 | 813 |
| Classification test | 3,724 | 76 | 243 | 822 |
| Predicted-rate chain test | 3,374 | 55 | 224 | 748 |

## 3. Rate and segmentation results

| Rate cohort | Rows | R² | RMSE (pp) | MAE (pp) |
| --- | ---: | ---: | ---: | ---: |
| Validation | 4,379 | 0.9079 | 0.9812 | 0.7586 |
| Test | 4,401 | 0.9070 | 0.9746 | 0.7509 |

R² is relative to predicting the cohort mean under squared error. RMSE and MAE quantify actual rate error in percentage points. GMM test silhouette is 0.2336, Davies–Bouldin 4.3600, and Calinski–Harabasz 217.8447 over 4,865 rows.

## 4. Interpretation and saved evidence

The selected estimator decisions were made on validation. This previously explored public data supports an internal holdout result. It lacks verified borrower IDs and independent evidence of grade availability. The measurements do not establish external generalization, fairness, or production calibration.

[Exact evaluation and assertions](verification_results.json), [evaluation plots](figures/evaluation.png), [ONNX parity checks](14_onnx_conversion_report.md), and [leakage audit](LEAKAGE_AUDIT.md).
