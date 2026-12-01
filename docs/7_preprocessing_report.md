# Phase 7 · Preprocessing

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective and tools

Notebook 05 and `src/preprocessing_pipeline.py` turn task-specific raw inputs into a consistent numeric matrix. pandas handles row operations. scikit-learn supplies the imputer, encoders and scaler. Joblib saves per-task fitted objects.

## 2. Transformation order

| Step | Implementation and reason |
| --- | --- |
| Select schema and repair chronology | Keep expected raw fields and cap employment/history at age minus 18. Identifiers never enter the transform |
| Recompute model ratio | Use amount / (income + 1) to match the fitted model. The cleaned source ratio and API-displayed ratio use amount / income |
| Impute available inputs | Fit training medians for employment in both tasks and rate in classification. Missing regression targets were dropped before this phase |
| Clip numeric tails | Compute Q1 − 1.5 × IQR and Q3 + 1.5 × IQR per numeric column on imputed training data, then apply frozen bounds |
| Encode grade and categories | Encode grade A–G in order, one-hot encode home and purpose, map prior default Y/N to 1/0. Drop the OTHER home indicator so OTHER is represented by zeros across the retained home indicators |
| Standardize | Fit a separate StandardScaler per task for continuous fields and ordinal grade. Remove credit-history length from the processed output after it has been used in cleaning and transformation |
| Match precision | Round-trip float64 columns through float32 and its decimal representation so the API reproduces the notebook CSV boundary |

A constant regression compatibility field named `loan_status` is created internally. It uses no observed outcomes and is absent from the scaler inputs and final estimator features.

## 3. Fit scope and verification

| Task | Training rows | Base scaler fitted rows |
| --- | ---: | ---: |
| Classification | 22,682 | 22,682 |
| Regression | 20,534 | 20,534 |

Validation, test and API requests apply the fitted transforms only. Evaluation independently refits training statistics and compares the reconstructed matrices with saved features. Capping improves consistency but may suppress valid extreme values.

## 4. Saved outputs

`models/Notebook_pipelines/preprocessing_pipeline.joblib`, `data/processed_data/`, [preprocessing audit](preprocessing_audit.json), [source](../src/preprocessing_pipeline.py).
