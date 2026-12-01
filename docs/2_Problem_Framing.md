# Phase 2 · Problem framing

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Decide what each model predicts, which fields are available when it runs, and how to judge its output.

## 2. Targets and measurement

| Task | Target or output | Validation/test measurements |
| --- | --- | --- |
| Classification | `loan_status` (default 1, non-default 0) | F1 at 0.60 plus precision, recall, ROC-AUC, average precision and Brier score |
| Regression | `loan_int_rate` | R² plus RMSE and MAE, both in interest-rate percentage points |
| Segmentation | GMM component and membership | Silhouette, Davies–Bouldin and Calinski–Harabasz, plus minimum cluster representation during selection |

## 3. Application-time decisions

Existing loans supply an assigned rate. New applicants supply a preassigned A–G grade and omit the rate. The rate model estimates it, then the classifier and GMM consume it. The same applicant grouping is used for both supervised tasks so an entire chain can be evaluated on mutually held-out profiles.

Scores below 0.60 yield the demo APPROVED label and scores at or above it yield REJECTED. The observed label is default. The rule is illustrative and carries no estimated lender costs or independent calibration guarantees. Loan grade is a critical availability assumption. A grade created using later information would make the evaluation misleading.

## 4. Verification references

[Data and target roles](3_data.md), [leakage audit](LEAKAGE_AUDIT.md), [selection protocol](10_model_training_report.md), and [test results](11_model_evaluation_report.md).
