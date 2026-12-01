# Phase 13 · Selected model metadata

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Record the fitted release choices, exact parameters, validation rationale, held-out measurements and cluster labels in one application-readable file. Notebook 11 and [selection source](../src/model_selection.py) read selected artifacts and the evaluation report. The winners are already determined during phase 10.

## 2. Selection decisions

| Task | Selected artifact | Validation criterion | Held-out observation |
| --- | --- | --- | --- |
| Classification | `cls_LightGBM.joblib` | Best F1 0.8377 at 0.60 among seven settings | F1 0.8375 and ROC-AUC 0.9498 |
| Interest rate | `reg_RandomForest.joblib` | Best R² 0.907933 among six forests | R² 0.9070 and RMSE 0.9746 pp |
| Segmentation | `cluster_GMM.joblib` | Best eligible silhouette 0.2261 among four covariance choices | Silhouette 0.2336 |

The GMM eligibility rule requires each cluster to cover at least 10% of validation. This avoids choosing a separation score driven by a very small cluster. The test observations are recorded after selection.

## 3. Cluster labels

The evaluator groups training predictions and ranks components using the sum of mean income and mean loan amount, each normalized by its largest component mean.

| Component | Display label | Mean income | Mean loan amount | Mean age |
| --- | --- | ---: | ---: | ---: |
| 0 | High Value Borrower | 86,632.32 | 13,782.66 | 31.17 |
| 1 | Standard Borrower | 58,999.39 | 8,130.95 | 26.52 |

These labels describe relative training profiles. They carry no verified profitability or repayment interpretation. The API uses the stored mapping because component IDs can change when refitted.

## 4. Saved output

[Final model config](../models/Project_Parameter_Files/Evalution_result/final_model_config.json) stores actual estimator parameters, threshold, metrics, label mapping and evaluation protocol. See [training](10_model_training_report.md) and [test evidence](verification_results.json).
